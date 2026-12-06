#!/usr/bin/env -S bronze run
// Convert an open_clip ViT safetensors checkpoint into the Hugging Face CLIP
// layout that brolm (src/clip.cpp, src/clip_image.cpp, src/clip_score.cpp) and
// bro.lm.loadClip read.
//
// Transformations performed (all other tensors are copied bit-for-bit):
//   * attention: split attn.in_proj_weight (3D, D) & in_proj_bias (3D,) into
//     self_attn.{q,k,v}_proj.{weight,bias}.
//   * projections: transpose 2D visual.proj (Dv, E) and text_projection (Dt, E)
//     to HF nn.Linear (E, D) layout.
//   * layernorms: ln_pre -> pre_layrnorm (HF spelling), ln_post ->
//     post_layernorm, ln_final -> final_layer_norm.
//   * writes model.safetensors, config.json, and copies vocab.json + merges.txt.
//
// Usage:
//   bronze run scripts/convert-openclip.js -- SRC_DIR OUT_DIR
//       [--act gelu|quick_gelu] [--dtype fp32|fp16]

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

function f16ToF32(h) {
    const sign = (h & 0x8000) << 16, exp = (h >>> 10) & 0x1F, mant = h & 0x03FF;
    let bits;
    if (exp === 0) {
        if (mant === 0) bits = sign;
        else {
            let e = -14, m = mant;
            while ((m & 0x0400) === 0) { m <<= 1; e--; }
            bits = sign | ((e + 127) << 23) | ((m & 0x03FF) << 13);
        }
    } else if (exp === 31) bits = sign | 0x7F800000 | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    _u32View[0] = bits >>> 0;
    return _f32View[0];
}

function bf16ToF32(b) { _u32View[0] = (b << 16) >>> 0; return _f32View[0]; }

function f32ToF16(v) {
    _f32View[0] = v;
    const x = _u32View[0], sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xFF) - 127, mant = x & 0x007FFFFF;
    if (exp === 128) return sign | 0x7C00 | (mant ? ((mant >>> 13) || 1) : 0);
    if (exp > 15) return sign | 0x7C00;
    if (exp >= -14) {
        const h = ((exp + 15) << 10) | (mant >>> 13), rem = mant & 0x1FFF;
        return sign | (h + ((rem > 0x1000 || (rem === 0x1000 && (h & 1))) ? 1 : 0));
    }
    if (exp < -25) return sign;
    const full = 0x00800000 | mant, shift = -exp - 1, h = full >>> shift;
    const half = 1 << (shift - 1), rem = full & ((1 << shift) - 1);
    return sign | (h + ((rem > half || (rem === half && (h & 1))) ? 1 : 0));
}

function dtypeBytes(dtype) {
    if (dtype === "F32" || dtype === "I32") return 4;
    if (dtype === "F16" || dtype === "BF16") return 2;
    if (dtype === "I64") return 8;
    if (dtype === "U8" || dtype === "BOOL") return 1;
    throw new Error(`unsupported safetensors dtype: ${dtype}`);
}

function usage() {
    console.log(
        "Usage: bronze run scripts/convert-openclip.js -- SRC_DIR OUT_DIR [options]\n\n" +
        "Convert an open_clip ViT safetensors checkpoint into HF CLIP layout for brolm.\n\n" +
        "Arguments:\n" +
        "  SRC_DIR                 Snapshot dir (open_clip_config.json + open_clip_model.safetensors)\n" +
        "  OUT_DIR                 Output directory (writes model.safetensors + config.json)\n\n" +
        "Options:\n" +
        "  --act gelu|quick_gelu   Override activation (default: from open_clip_config.json)\n" +
        "  --dtype fp32|fp16       Output tensor dtype (default: fp32)\n" +
        "  -h, --help              Show this help message and exit"
    );
}

function loadSafetensors(path) {
    const raw = Bronze.fs.readBytes(path);
    if (raw.byteLength < 8) throw new Error(`truncated safetensors file: ${path}`);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const headerLen = dv.getUint32(4, true) * 4294967296 + dv.getUint32(0, true);
    const dataStart = 8 + headerLen;
    if (dataStart > raw.byteLength) throw new Error(`invalid safetensors header length in ${path}`);
    const header = JSON.parse(new TextDecoder().decode(raw.subarray(8, dataStart)));
    const sd = new Map();
    for (const [key, meta] of Object.entries(header)) {
        if (key === "__metadata__") continue;
        const [off0, off1] = meta.data_offsets;
        const k = key.startsWith("module.") ? key.slice(7) : key;
        sd.set(k, { dtype: meta.dtype, shape: meta.shape, bytes: raw.subarray(dataStart + off0, dataStart + off1) });
    }
    return sd;
}

function req(sd, name) {
    const t = sd.get(name);
    if (!t) throw new Error(`missing required tensor '${name}'`);
    return t;
}

function transpose2D(t) {
    if (t.shape.length !== 2) throw new Error(`expected 2D tensor for transpose, got ${t.shape}`);
    const [rows, cols] = t.shape, elem = dtypeBytes(t.dtype);
    const out = new Uint8Array(rows * cols * elem), src = t.bytes;
    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const sOff = (r * cols + c) * elem, dOff = (c * rows + r) * elem;
            for (let b = 0; b < elem; b++) out[dOff + b] = src[sOff + b];
        }
    }
    return { dtype: t.dtype, shape: [cols, rows], bytes: out };
}

function splitAttention(sd, out, src, dst) {
    const w = req(sd, src + "attn.in_proj_weight");
    const b = req(sd, src + "attn.in_proj_bias");
    const d = w.shape[1], wChunk = d * d * dtypeBytes(w.dtype), bChunk = d * dtypeBytes(b.dtype);
    const names = ["q_proj", "k_proj", "v_proj"];
    for (let i = 0; i < 3; i++) {
        out.set(`${dst}self_attn.${names[i]}.weight`, {
            dtype: w.dtype, shape: [d, d], bytes: w.bytes.subarray(i * wChunk, (i + 1) * wChunk),
        });
        out.set(`${dst}self_attn.${names[i]}.bias`, {
            dtype: b.dtype, shape: [d], bytes: b.bytes.subarray(i * bChunk, (i + 1) * bChunk),
        });
    }
    out.set(dst + "self_attn.out_proj.weight", req(sd, src + "attn.out_proj.weight"));
    out.set(dst + "self_attn.out_proj.bias", req(sd, src + "attn.out_proj.bias"));
}

function convertBlock(sd, out, src, dst) {
    splitAttention(sd, out, src, dst);
    for (const [a, b] of [["ln_1", "layer_norm1"], ["ln_2", "layer_norm2"],
                          ["mlp.c_fc", "mlp.fc1"], ["mlp.c_proj", "mlp.fc2"]]) {
        out.set(`${dst}${b}.weight`, req(sd, `${src}${a}.weight`));
        out.set(`${dst}${b}.bias`, req(sd, `${src}${a}.bias`));
    }
}

function countLayers(sd, prefix) {
    let n = 0;
    while (sd.has(`${prefix}${n}.ln_1.weight`)) n++;
    return n;
}

function convert(sd) {
    if (!sd.has("visual.conv1.weight") || !sd.has("visual.proj")) {
        throw new Error("not an open_clip ViT checkpoint (no visual.conv1 / visual.proj); " +
                        "ModifiedResNet and timm towers are not supported");
    }
    const out = new Map();
    const v = "vision_model.";
    out.set(v + "embeddings.patch_embedding.weight", req(sd, "visual.conv1.weight"));
    out.set(v + "embeddings.class_embedding", req(sd, "visual.class_embedding"));
    out.set(v + "embeddings.position_embedding.weight", req(sd, "visual.positional_embedding"));
    out.set(v + "pre_layrnorm.weight", req(sd, "visual.ln_pre.weight"));
    out.set(v + "pre_layrnorm.bias", req(sd, "visual.ln_pre.bias"));
    const nv = countLayers(sd, "visual.transformer.resblocks.");
    for (let i = 0; i < nv; i++) {
        convertBlock(sd, out, `visual.transformer.resblocks.${i}.`, `${v}encoder.layers.${i}.`);
    }
    out.set(v + "post_layernorm.weight", req(sd, "visual.ln_post.weight"));
    out.set(v + "post_layernorm.bias", req(sd, "visual.ln_post.bias"));
    out.set("visual_projection.weight", transpose2D(req(sd, "visual.proj")));

    const t = "text_model.";
    out.set(t + "embeddings.token_embedding.weight", req(sd, "token_embedding.weight"));
    out.set(t + "embeddings.position_embedding.weight", req(sd, "positional_embedding"));
    const nt = countLayers(sd, "transformer.resblocks.");
    for (let i = 0; i < nt; i++) {
        convertBlock(sd, out, `transformer.resblocks.${i}.`, `${t}encoder.layers.${i}.`);
    }
    out.set(t + "final_layer_norm.weight", req(sd, "ln_final.weight"));
    out.set(t + "final_layer_norm.bias", req(sd, "ln_final.bias"));
    out.set("text_projection.weight", transpose2D(req(sd, "text_projection")));
    out.set("logit_scale", req(sd, "logit_scale"));

    const conv = req(sd, "visual.conv1.weight");
    const facts = {
        vision_layers: nv,
        vision_width: conv.shape[0],
        patch_size: conv.shape[2],
        vision_tokens: req(sd, "visual.positional_embedding").shape[0],
        vision_mlp: req(sd, "visual.transformer.resblocks.0.mlp.c_fc.weight").shape[0],
        text_layers: nt,
        text_width: req(sd, "token_embedding.weight").shape[1],
        vocab_size: req(sd, "token_embedding.weight").shape[0],
        context_length: req(sd, "positional_embedding").shape[0],
        text_mlp: req(sd, "transformer.resblocks.0.mlp.c_fc.weight").shape[0],
        embed_dim: req(sd, "visual.proj").shape[1],
    };
    return { out, facts };
}

function buildConfig(oc, facts, act) {
    const mc = oc.model_cfg, vc = mc.vision_cfg, tc = mc.text_cfg;
    const grid = Math.floor(vc.image_size / vc.patch_size);
    if (1 + grid * grid !== facts.vision_tokens || vc.patch_size !== facts.patch_size) {
        throw new Error("open_clip_config.json disagrees with the checkpoint's vision shapes");
    }
    if (tc.width !== facts.text_width || tc.layers !== facts.text_layers) {
        throw new Error("open_clip_config.json disagrees with the checkpoint's text shapes");
    }
    const vHeads = Math.floor(facts.vision_width / (vc.head_width || 64));
    const pre = oc.preprocess_cfg || {};
    return {
        architectures: ["CLIPModel"],
        model_type: "clip",
        projection_dim: facts.embed_dim,
        logit_scale_init_value: 2.6592,
        converted_from: "open_clip",
        text_config: {
            model_type: "clip_text_model", vocab_size: facts.vocab_size,
            max_position_embeddings: facts.context_length, hidden_size: facts.text_width,
            num_attention_heads: tc.heads, num_hidden_layers: facts.text_layers,
            intermediate_size: facts.text_mlp, layer_norm_eps: 1e-5, hidden_act: act,
            projection_dim: facts.embed_dim, bos_token_id: 49406, eos_token_id: 49407, pad_token_id: 1,
        },
        vision_config: {
            model_type: "clip_vision_model", image_size: vc.image_size, patch_size: facts.patch_size,
            num_channels: 3, hidden_size: facts.vision_width, num_attention_heads: vHeads,
            num_hidden_layers: facts.vision_layers, intermediate_size: facts.vision_mlp,
            layer_norm_eps: 1e-5, hidden_act: act, projection_dim: facts.embed_dim,
        },
        preprocess: {
            image_mean: pre.mean || [0.48145466, 0.4578275, 0.40821073],
            image_std: pre.std || [0.26862954, 0.26130258, 0.27577711],
            interpolation: pre.interpolation || "bicubic",
            resize_mode: pre.resize_mode || "shortest",
        },
    };
}

function writeConvertedTensor(dstBytes, dstOffset, tensor, targetDtype) {
    if (tensor.dtype === targetDtype) { dstBytes.set(tensor.bytes, dstOffset); return; }
    const src = tensor.bytes;
    const srcDv = new DataView(src.buffer, src.byteOffset, src.byteLength);
    const dstDv = new DataView(dstBytes.buffer, dstBytes.byteOffset + dstOffset);
    const numel = Math.floor(src.byteLength / dtypeBytes(tensor.dtype));
    const toF16 = targetDtype === "F16";
    for (let i = 0; i < numel; i++) {
        let v;
        if (tensor.dtype === "F32") v = srcDv.getFloat32(i * 4, true);
        else if (tensor.dtype === "F16") v = f16ToF32(srcDv.getUint16(i * 2, true));
        else if (tensor.dtype === "BF16") v = bf16ToF32(srcDv.getUint16(i * 2, true));
        else throw new Error(`cannot convert dtype ${tensor.dtype} -> ${targetDtype}`);
        if (toF16) dstDv.setUint16(i * 2, f32ToF16(v), true);
        else dstDv.setFloat32(i * 4, v, true);
    }
}

function saveSafetensors(path, tensors, targetDtype) {
    const outElem = dtypeBytes(targetDtype);
    const header = {
        __metadata__: { format: "pt", converted_from: "open_clip", converter: "brolm/scripts/convert-openclip.js" },
    };
    const layout = [];
    let offset = 0;
    for (const [name, t] of tensors.entries()) {
        const nbytes = t.shape.reduce((a, b) => a * b, 1) * outElem;
        header[name] = { dtype: targetDtype, shape: t.shape, data_offsets: [offset, offset + nbytes] };
        layout.push([t, offset]);
        offset += nbytes;
    }
    const headerBytes = new TextEncoder().encode(JSON.stringify(header));
    const outBuf = new Uint8Array(8 + headerBytes.byteLength + offset);
    const dv = new DataView(outBuf.buffer);
    dv.setUint32(0, headerBytes.byteLength >>> 0, true);
    dv.setUint32(4, Math.floor(headerBytes.byteLength / 4294967296), true);
    outBuf.set(headerBytes, 8);
    const dataStart = 8 + headerBytes.byteLength;
    for (const [t, off] of layout) writeConvertedTensor(outBuf, dataStart + off, t, targetDtype);
    Bronze.fs.writeBytes(path, outBuf);
}

function parseArgs(args) {
    const pos = [];
    let act = "", dtype = "fp32";
    for (let i = 0; i < args.length; i++) {
        const a = args[i];
        if (a === "-h" || a === "--help") { usage(); Bronze.exit(0); }
        else if (a === "--act") act = args[++i] || "";
        else if (a === "--dtype") dtype = args[++i] || "";
        else if (a.startsWith("-")) { console.error(`error: unknown option '${a}'`); usage(); Bronze.exit(2); }
        else pos.push(a);
    }
    if (pos.length !== 2) { console.error("error: expected SRC_DIR OUT_DIR"); usage(); Bronze.exit(2); }
    if (act && act !== "gelu" && act !== "quick_gelu") {
        console.error(`error: invalid --act '${act}' (expected gelu or quick_gelu)`); Bronze.exit(2);
    }
    if (dtype !== "fp32" && dtype !== "fp16") {
        console.error(`error: invalid --dtype '${dtype}' (expected fp32 or fp16)`); Bronze.exit(2);
    }
    return { src: pos[0], out: pos[1], act, dtype };
}

function main() {
    const opts = parseArgs(Bronze.args);
    const cfgPath = Bronze.path.join(opts.src, "open_clip_config.json");
    const stPath = Bronze.path.join(opts.src, "open_clip_model.safetensors");
    if (!Bronze.fs.isFile(cfgPath)) { console.error(`error: missing ${cfgPath}`); Bronze.exit(1); }
    if (!Bronze.fs.isFile(stPath)) { console.error(`error: missing ${stPath}`); Bronze.exit(1); }

    const oc = JSON.parse(Bronze.fs.readText(cfgPath));
    const act = opts.act || (oc.model_cfg.quick_gelu ? "quick_gelu" : "gelu");
    const { out: tensors, facts } = convert(loadSafetensors(stPath));
    const cfg = buildConfig(oc, facts, act);
    const targetDtype = opts.dtype === "fp16" ? "F16" : "F32";

    Bronze.fs.mkdir(opts.out);
    saveSafetensors(Bronze.path.join(opts.out, "model.safetensors"), tensors, targetDtype);
    Bronze.fs.writeText(Bronze.path.join(opts.out, "config.json"), JSON.stringify(cfg, null, 2) + "\n");
    for (const name of ["vocab.json", "merges.txt"]) {
        const p = Bronze.path.join(opts.src, name);
        if (Bronze.fs.isFile(p)) Bronze.fs.writeBytes(Bronze.path.join(opts.out, name), Bronze.fs.readBytes(p));
    }
    console.log(
        `wrote ${opts.out}: ${tensors.size} tensors, vision ${facts.vision_layers}x` +
        `${facts.vision_width} /${facts.patch_size}, text ${facts.text_layers}x` +
        `${facts.text_width}, embed ${facts.embed_dim}, act ${act}`
    );
}

main();

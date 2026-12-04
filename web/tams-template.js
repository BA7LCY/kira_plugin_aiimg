// TAMS 专用 JSONC 编辑与手动图片模板；只补缺失值，不覆盖已有设置。
export function parseTamsJSONC(text) {
  const input = String(text ?? "");
  const output = [];
  let quoted = false;
  let escaped = false;
  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];
    if (quoted) {
      output.push(ch);
      if (escaped) escaped = false;
      else if (ch === "\\") escaped = true;
      else if (ch === '"') quoted = false;
      continue;
    }
    if (ch === '"') {
      quoted = true;
      output.push(ch);
      continue;
    }
    if (ch === "/" && input[i + 1] === "/") {
      output.push(" ", " ");
      i += 2;
      while (i < input.length && input[i] !== "\n" && input[i] !== "\r") {
        output.push(" ");
        i += 1;
      }
      i -= 1;
      continue;
    }
    if (ch === "/" && input[i + 1] === "*") {
      output.push(" ", " ");
      i += 2;
      while (i < input.length && !(input[i] === "*" && input[i + 1] === "/")) {
        output.push(input[i] === "\n" || input[i] === "\r" ? input[i] : " ");
        i += 1;
      }
      if (i >= input.length) throw new Error("JSONC 块注释未闭合，请补上 */");
      output.push(" ", " ");
      i += 1;
      continue;
    }
    output.push(ch);
  }
  return JSON.parse(output.join("").trim() || "{}");
}

const IMAGE_DEFAULTS = {
  width: 512,
  height: 512,
  cfgScale: 3,
  steps: 20,
  sampler: "DPM++ 2M Karras",
  sdVae: "Automatic",
  negativePrompts: [],
  denoisingStrength: 0.75,
};

export function tamsTemplateValue(text) {
  const value = parseTamsJSONC(text);
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("TAMS 配置必须是 JSON 对象，不能用数组、null 或单个值");
  }
  if (Object.hasOwn(value, "image") &&
      (!value.image || typeof value.image !== "object" || Array.isArray(value.image))) {
    throw new Error("image 必须是 JSON 对象；请先修正，模板不会覆盖它");
  }
  // 已有值最后写入：用户明确填的 CFG、seed、列表和未知字段都优先保留。
  return { seed: 0, ...value, image: { ...IMAGE_DEFAULTS, ...(value.image || {}) } };
}

const NOTES = {
  seed: "非负整数，0 与插件原默认值一致；复现效果还取决于模型及平台。",
  image: "普通图片参数；模型 ID 由这一行的「模型」决定，不在这里填，也不用猜 ID。",
  "image.width": "宽度：512–1536 的 64 倍数，还须满足实际模型的面积限制；本次画幅参数优先。",
  "image.height": "高度：同上；这里的 512×512 仅是基础示例，不是所有模型的唯一画幅。",
  "image.cfgScale": "CFG 示例为 3；测试用 Qwen-Image 2.1 要求 1–4，其他模型按文档调整。已有值不会被按钮覆盖。",
  "image.steps": "采样步数：插件允许 1–60；20 是历史默认值，仍须按模型要求调整。",
  "image.sampler": "采样器：示例沿用插件默认；以所选模型实际支持的名称为准。",
  "image.sdVae": "VAE：示例 Automatic；特定模型需要指定时请按平台文档修改。",
  "image.negativePrompts": '负面提示词：默认空列表；需要时可填 [{"text":"blurry"}]，模型支持情况以平台为准。',
  "image.denoisingStrength": "图生图强度：0.75 是插件改图默认示例；按模型要求调整。普通图生图只收一张原图。",
};

function annotatedValue(value, path = [], depth = 0) {
  const pad = "  ".repeat(depth);
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return JSON.stringify(value, null, 2).replaceAll("\n", "\n" + pad);
  }
  const entries = Object.entries(value);
  if (!entries.length) return "{}";
  const lines = [];
  entries.forEach(([key, item], index) => {
    const nextPath = [...path, key];
    const noteKey = nextPath.length === 1 ? key :
      nextPath.length === 2 && path[0] === "image" ? "image." + key : "";
    const innerPad = "  ".repeat(depth + 1);
    if (Object.hasOwn(NOTES, noteKey)) lines.push(innerPad + "// " + NOTES[noteKey]);
    lines.push(innerPad + JSON.stringify(key) + ": " +
      annotatedValue(item, nextPath, depth + 1) + (index < entries.length - 1 ? "," : ""));
  });
  return "{\n" + lines.join("\n") + "\n" + pad + "}";
}

const OPTIONAL_EXAMPLES = [
  "/*",
  "可选 LoRA（以下全部是注释，默认不启用，也不会发送给 TAMS）：",
  "需要时把 lora 字段放到上面的 image 对象中，并按 JSON 规则补逗号。",
  "先将 loraModel 换成你有权限的真实数字 ID；weight 要用有限数字，范围按平台与模型要求。",
  '"lora": {',
  '  "items": [',
  '    {"loraModel": "替换为真实LoRA数字ID", "weight": 1}',
  "  ]",
  "}",
  "不用 LoRA 时删除该字段，或将 items 留空。访问密钥不要贴到聊天里。",
  "*/",
  "",
  "/*",
  "可选工作流模板（以下仍是注释，默认不启用）：",
  "需要时把 image_workflow 放到 TAMS 根对象中，不是 image 中；启用后会替代普通 stage 生图。",
  "必须替换真实模板 ID、节点 ID、字段名和字段默认值，不能凭示例编号猜节点。",
  '"image_workflow": {',
  '  "templateId": "替换为真实模板数字ID",',
  '  "check": true,',
  '  "fields": {"fieldAttrs": []},',
  '  "bindings": [',
  '    {"nodeId": "真实提示词节点ID", "fieldName": "text", "source": "prompt"},',
  '    {"nodeId": "真实图片节点ID", "fieldName": "image", "source": "image:0"}',
  "  ]",
  "}",
  "纯文生且无图片输入时不放 image:0 绑定；有图片时必须按实际模板绑定每张输入图。",
  "fields.fieldAttrs 按真实模板详情补全；只有示例、空 fields 并不证明工作流可运行。",
  "只复制并修改要启用的参数片段，不要把本段中文说明当作参数。",
  "*/",
  "",
  "/*",
  "可选普通视频（以下全部是注释，默认不启用，不会创建视频任务）：",
  "把视频相关字段合并到上面的 TAMS 根对象，保留原 image；不要放进 image 中。",
  "video_model 必须换成有权限、支持视频的真实数字 ID，不能沿用当前图片模型 ID。",
  "480×832、16fps、81帧、16n+1 仅是 WAN 2.1 类结构示例，换模型必须核对限制。",
  "本插件所用的视频两套公开视频字段仍未做平台视频验收，模板不保证实际模型可运行。",
  "{",
  '  "video_model": "替换为真实视频模型数字ID",',
  '  "video_dialect": "workspace",',
  '  "video_frame_step": 16,',
  '  "video_preprocessor": "depth",',
  '  "video_sizes": {',
  '    "9:16": [480, 832],',
  '    "16:9": [832, 480],',
  '    "1:1": [512, 512]',
  "  },",
  '  "video": {',
  '    "width": 480,',
  '    "height": 832,',
  '    "fps": 16,',
  '    "totalFrames": 81,',
  '    "negativePrompts": []',
  "  }",
  "}",
  "video_dialect 默认 workspace（对应平台 Workspace 示例）；旧配置写 camel 才用 VIDEO_DIFFUSION/videoDiffusion 那套，不自动换格式重发。",
  "video_sizes 将比例标签映射到模型兼容像素；示例是近似画幅，不是任意模型通用尺寸。",
  "指定秒数时按 秒数×fps+1 换算并向上对齐 video_frame_step×n+1，最多255帧；工具仍限制4–12秒。",
  "文生视频不带参考；图生视频首帧、首尾帧由工具本次 image / last_frame 传入，不在这里写上传资源。",
  "generationMode 在 camel 下按本次输入选择；workspace 固定 STABLE，首帧仍从 inputInitialize 传入。",
  "video_preprocessor 只用于 reference_video 参考；仅收已有 TAMS 视频资源 ID，不收 URL 或本地路径。",
  "需要视频工作流时另配 video_workflow 和真实节点绑定，本片段仅普通视频；没有音频输入字段。",
  "*/",
].join("\n");

export function tamsTemplateText(text) {
  return "// 手动基础模板：仅补缺失参数，已有值保留；请按实际模型调整。\n" +
    "// 支持 // 和 /* */ 注释；生成时自动忽略注释，保存时这份文本原样保留。\n" +
    "// LoRA、工作流、视频在末尾注释中；点按钮不会保存配置或创建任务。\n" +
    annotatedValue(tamsTemplateValue(text)) + "\n\n" + OPTIONAL_EXAMPLES + "\n";
}

// 图片和视频详情、元数据与原文件下载；不改写图库原文件。

export function createGalleryDetail(ctx) {
  const { state, api, galleryKindLabel, formatBytes, galleryVersion, galleryFileUrl, BASE, favoriteImage, deleteImage } = ctx;
  const { el, iconNode, $ } = ctx.ui;

  // 详情开关的代际号：每次打开或关闭都递增，迟到的图片加载结果只认自己那一代。
  let modalEpoch = 0;

  // 关闭或替换前暂停已挂载媒体并摘掉地址，避免隐藏的详情节点继续持有资源。
  function releaseModalMedia(modal) {
    if (!modal) return;
    let nodes = [];
    try {
      nodes = Array.from(modal.querySelectorAll(".modal-canvas img, .modal-canvas video"));
    } catch (error) {
      nodes = [];
    }
    for (const node of nodes) {
      try {
        if (typeof node.pause === "function") node.pause();
      } catch (error) {
        /* 暂停失败不影响摘地址，继续走后面的释放步骤。 */
      }
      node.onload = null;
      node.onerror = null;
      try {
        node.removeAttribute("src");
      } catch (error) {
        /* 个别节点没有 removeAttribute，跳过即可。 */
      }
      try {
        if (typeof node.load === "function") node.load();
      } catch (error) {
        /* 释放尽力而为，失败时留待页面卸载回收。 */
      }
      try {
        if (typeof node.remove === "function") node.remove();
      } catch (error) {
        /* 个别节点摘除失败不阻塞其他媒体；外层内容替换仍会移除旧弹窗。 */
      }
    }
  }

  // 共用入口只回调代次失效和媒体释放，不关闭也不整体替换弹窗，避免循环调用。
  function disposeImageModalMedia(modal) {
    modalEpoch += 1;
    releaseModalMedia(modal);
  }

  function replaceImageModalContents(...children) {
    if (typeof ctx.ui.replaceModalContents === "function") {
      ctx.ui.replaceModalContents(...children);
      return;
    }
    // 保留独立详情组件及旧注入接口的使用方式。
    const modal = $("#modal");
    disposeImageModalMedia(modal);
    modal.replaceChildren(...children);
  }

  function closeImageModal() {
    modalEpoch += 1;
    if (typeof ctx.ui.replaceModalContents === "function" && typeof ctx.ui.closeModal === "function") {
      ctx.ui.closeModal();
      return;
    }
    state.modelRequestId = (state.modelRequestId || 0) + 1;
    const modal = $("#modal");
    releaseModalMedia(modal);
    modal.classList.add("hidden");
    modal.replaceChildren();
  }

  function openImage(imageId) {
    const image = state.gallery.find((item) => item.id === imageId);
    const modal = $("#modal");
    replaceImageModalContents();
    modalEpoch += 1;
    const epoch = modalEpoch;
    const favorited = Boolean(image?.favorite);
    const shell = el("div", { class: "modal-shell" });
    shell.append(
      el(
        "div",
        { class: "modal-head" },
        el("h3", { class: "modal-title" }, "图片"),
        el("span", { class: "spacer" }),
        el(
          "button",
          { class: "icon-btn", type: "button", "data-action": "modal-close", title: "关闭" },
          iconNode("close")
        )
      )
    );
  
    const isVideo = String(image?.kind || "image") === "video";
    const picture = isVideo
      ? el("video", { controls: "controls", playsinline: "" })
      : el("img", { alt: "" });
    const canvas = el("div", { class: "modal-canvas" }, picture);
  
    const info = el("div", { class: "modal-info" });
    info.append(
      el(
        "div",
        { class: "modal-meta" },
        [image?.model, image?.size].filter(Boolean).join(" · ") || "生成结果"
      )
    );
    const facts = el("div", { class: "modal-facts", id: "image-facts" });
    facts.dataset.image = imageId;
    info.append(facts);
    info.append(el("h4", { class: "modal-section-title" }, "生成提示词"));
    info.append(
      el(
        "pre",
        { class: "modal-prompt-text" },
        String(image?.prompt || "").trim() || "这条记录没有留下提示词"
      )
    );
    info.append(
      el(
        "div",
        { class: "modal-sub" },
        [image?.provider, formatStamp(image?.created_at)].filter(Boolean).join(" · ")
      )
    );
    const actions = el("div", { class: "modal-actions" });
    actions.append(
      el(
        "button",
        {
          class: favorited ? "btn small ghost is-on" : "btn small ghost",
          type: "button",
          "data-action": "image-favorite",
          "data-image": imageId,
          "data-favorite": favorited ? "1" : "0",
        },
        iconNode("star"),
        favorited ? "取消收藏" : "收藏"
      ),
      el(
        "button",
        { class: "btn small ghost danger-text", type: "button", "data-action": "image-delete", "data-image": imageId },
        iconNode("trash"),
        "删除"
      ),
      el(
        "button",
        { class: "btn small", type: "button", "data-action": "image-download", "data-image": imageId },
        iconNode("save"),
        "下载原图"
      )
    );
    info.append(actions);
  
    shell.append(el("div", { class: "modal-main" }, canvas, info));
    modal.append(shell);
    modal.classList.remove("hidden");
    const viewId = encodeURIComponent(imageId);
    // 先显示缩略图；较大的 GIF 在后台读取动画预览，加载完成后才替换。
    if (!isVideo) {
      const isGif = String(image?.format || "").toLowerCase() === "gif";
      const version = galleryVersion();
      const fallbackUrl = `${BASE}/gallery/preview?image_id=${viewId}&v=${version}`;
      const previewUrl = isGif ? `${fallbackUrl}&format=webp` : fallbackUrl;
      const thumbUrl = `${BASE}/gallery/thumb?image_id=${viewId}&v=${version}`;
      picture.src = thumbUrl;
      picture.onerror = () => {
        // 详情已经关掉或换了别的图，这次失败就不该再改界面。
        if (epoch !== modalEpoch) return;
        // src 读回来是绝对地址，得比原始属性，否则兜底永远不会触发。
        if (picture.dataset.fallback || picture.getAttribute("src") !== thumbUrl) return;
        picture.dataset.fallback = "file";
        picture.src = `${BASE}/gallery/file?image_id=${viewId}&v=${version}`;
      };
      const full = new Image();
      full.decoding = "async";
      let loadingUrl = previewUrl;
      full.onload = () => {
        if (epoch !== modalEpoch) return;
        picture.onerror = null;
        picture.src = loadingUrl;
      };
      full.onerror = () => {
        if (epoch !== modalEpoch) return;
        // 用加载阶段而非浏览器规范化后的绝对 src 判定；最多兜底一次。
        if (isGif && loadingUrl === previewUrl) {
          loadingUrl = fallbackUrl;
          full.src = loadingUrl;
        } else {
          full.onload = null;
          full.onerror = null;
        }
      };
      full.src = previewUrl;
    } else {
      // 视频详情和懒加载的暂停封面共用同一个鉴权原文件地址。
      picture.preload = "metadata";
      picture.src = galleryFileUrl(imageId);
    }
    loadImageDetail(imageId);
  }

  function imageDetailNodes(item) {
    const rows = [
      ["服务商", item.provider],
      ["模型", item.model],
      ["尺寸", item.size],
      ["类型", galleryKindLabel(item.kind)],
      ["格式", String(item.format || "").toUpperCase()],
      ["创建时间", formatStamp(item.created_at)],
      ["收藏", item.favorite ? "是" : "否"],
      ["文件大小", formatBytes(Number(item.bytes) || 0)],
      ["文件名", item.filename],
    ];
    return rows
      .filter(([, value]) => String(value ?? "").trim() !== "")
      .map(([label, value]) =>
        el(
          "div",
          { class: "modal-fact" },
          el("span", { class: "k" }, label),
          el("span", { class: "v" }, String(value))
        )
      );
  }

  async function loadImageDetail(imageId) {
    const box = $("#image-facts");
    if (!box || !imageId) return;
    try {
      const data = await api(`/gallery/item/${encodeURIComponent(imageId)}`);
      if (box.dataset.image !== imageId) return;
      if (!data.ok || !data.item) throw new Error(data.error || "详情读取失败");
      box.replaceChildren(...imageDetailNodes(data.item));
    } catch (error) {
      if (box.dataset.image !== imageId) return;
      const cached = (state.gallery || []).find((row) => row.id === imageId);
      box.replaceChildren(
        ...(cached
          ? imageDetailNodes(cached)
          : [el("div", { class: "modal-fact" }, "详情读取失败")])
      );
    }
  }

  function formatStamp(value) {
    const stamp = Number(value || 0);
    if (!stamp) return "";
    const date = new Date(stamp < 1e12 ? stamp * 1000 : stamp);
    if (Number.isNaN(date.getTime())) return "";
    return `${date.getMonth() + 1} 月 ${date.getDate()} 日 ${String(date.getHours()).padStart(2, "0")}:${String(
    date.getMinutes()
  ).padStart(2, "0")}`;
  }

  function downloadImage(imageId) {
    const image = state.gallery.find((item) => item.id === imageId);
    const link = document.createElement("a");
    link.href = `${BASE}/gallery/file?image_id=${encodeURIComponent(imageId)}&v=${galleryVersion()}`;
    link.download = image?.filename || `aiimg-${imageId}`;
    document.body.append(link);
    link.click();
    link.remove();
  }

  function handleGalleryDetailAction(button) {
    const action = button.dataset.action;
    if (action === "image-download") {
      downloadImage(button.dataset.image);
      return true;
    }
    return false;
  }

  async function handleImageModalAction(button) {
    const action = button.dataset.action;
    if (action === "image-favorite") {
      await favoriteImage(button.dataset.image, button.dataset.favorite !== "1");
      return true;
    }
    if (action === "image-delete") {
      const imageId = button.dataset.image;
      const epoch = modalEpoch;
      // 只有真的删掉才关详情：用户点取消或删除失败时留在原地，别让他以为图已经没了。
      const removed = await deleteImage(imageId);
      if (removed !== true || epoch !== modalEpoch || $("#image-facts")?.dataset.image !== imageId) return true;
      closeImageModal();
      return true;
    }
    if (action === "image-download") {
      await downloadImage(button.dataset.image);
    }
    return false;
  }

  return { disposeImageModalMedia, closeImageModal, openImage, imageDetailNodes, loadImageDetail, formatStamp, downloadImage, handleGalleryDetailAction, handleImageModalAction };
}

import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const NODE_ID = "Pixai-Tagger-ONNX";
const IMAGE_PREVIEW_WIDGET_NAME = "image_preview_box";
const PROMPT_OUTPUT_WIDGET_NAME = "prompt_output_box";
const DEFAULT_PROMPT_HEIGHT = 200;
const MIN_PROMPT_HEIGHT = 80;
const MAX_PROMPT_HEIGHT = 680;
const PROMPT_HEIGHT_STEP = 40;

async function copyTextToClipboard(text) {
	if (!text) return false;
	try {
		if (navigator.clipboard && window.isSecureContext) {
			await navigator.clipboard.writeText(text);
			return true;
		}
	} catch {
		// Fall back to hidden textarea copy below.
	}
	try {
		const ta = document.createElement("textarea");
		ta.value = text;
		ta.style.position = "fixed";
		ta.style.left = "-9999px";
		ta.style.top = "-9999px";
		document.body.appendChild(ta);
		ta.focus();
		ta.select();
		const ok = document.execCommand("copy");
		document.body.removeChild(ta);
		return ok;
	} catch {
		return false;
	}
}

function toPreviewText(text) {
	if (text == null) return "";
	if (Array.isArray(text)) {
		return text.filter((part) => part != null).join("\n\n");
	}
	return String(text);
}

function parseAnnotatedImagePath(rawValue) {
	if (typeof rawValue !== "string") return null;
	const trimmed = rawValue.trim();
	if (!trimmed || trimmed.startsWith("<")) return null;

	let folderType = "input";
	let cleanPath = trimmed;
	const suffixMatch = /\s*\[(input|output|temp)\]\s*$/i.exec(trimmed);
	if (suffixMatch) {
		folderType = suffixMatch[1].toLowerCase();
		cleanPath = trimmed.slice(0, suffixMatch.index).trim();
	}

	const norm = cleanPath.replace(/\\/g, "/");
	const lastSlash = norm.lastIndexOf("/");
	const subfolder = lastSlash >= 0 ? norm.slice(0, lastSlash) : "";
	const filename = lastSlash >= 0 ? norm.slice(lastSlash + 1) : norm;
	if (!filename) return null;

	return { filename, subfolder, type: folderType };
}

function buildViewUrl(item) {
	if (!item?.filename) return "";
	const params = new URLSearchParams({
		filename: item.filename,
		subfolder: item.subfolder ?? "",
		type: item.type ?? "input",
		t: String(Date.now()),
	});
	return api.apiURL(`/view?${params.toString()}`);
}

function setImagePreviewState(node, url) {
	const state = node?._pixaiImagePreview;
	if (!state) return;
	if (!url) {
		state.imgEl.style.display = "none";
		state.imgEl.removeAttribute("src");
		state.placeholderEl.style.display = "flex";
		state.container.style.background = "rgba(0, 0, 0, 0.22)";
		state.container.style.border = "1px dashed rgba(255, 255, 255, 0.16)";
		return;
	}
	state.imgEl.src = url;
}

function refreshImagePreviewFromValue(node, rawValue) {
	const parsed = parseAnnotatedImagePath(rawValue);
	if (!parsed) {
		setImagePreviewState(node, "");
		return;
	}
	setImagePreviewState(node, buildViewUrl(parsed));
}

function refreshImagePreviewFromOutput(node, message) {
	const firstImg = Array.isArray(message?.images) ? message.images[0] : null;
	if (firstImg?.filename) {
		setImagePreviewState(node, buildViewUrl(firstImg));
		return;
	}
	const imageWidget = node.widgets?.find((w) => w.name === "image");
	if (imageWidget) {
		refreshImagePreviewFromValue(node, imageWidget.value);
	}
}

function ensureTopImagePreviewWidget(node) {
	if (node.widgets?.some((w) => w.name === IMAGE_PREVIEW_WIDGET_NAME)) {
		return;
	}

	// Transparent wrapper with absolute-inset object-fit:contain image so resizing
	// the node scales the image cleanly with zero extra dark box borders.
	const container = document.createElement("div");
	container.style.position = "relative";
	container.style.width = "100%";
	container.style.height = "100%";
	container.style.minHeight = "96px";
	container.style.borderRadius = "8px";
	container.style.overflow = "hidden";
	container.style.background = "rgba(0, 0, 0, 0.22)";
	container.style.border = "1px dashed rgba(255, 255, 255, 0.16)";
	container.style.display = "flex";
	container.style.alignItems = "center";
	container.style.justifyContent = "center";
	container.style.cursor = "pointer";
	container.style.boxSizing = "border-box";
	container.title = "点击上传图片，或直接拖拽/粘贴图片到节点（缩放节点可动态放大/缩小预览图）";

	const imgEl = document.createElement("img");
	imgEl.style.position = "absolute";
	imgEl.style.inset = "0";
	imgEl.style.width = "100%";
	imgEl.style.height = "100%";
	imgEl.style.objectFit = "contain";
	imgEl.style.borderRadius = "8px";
	imgEl.style.display = "none";
	imgEl.style.pointerEvents = "none";
	imgEl.draggable = false;

	const placeholderEl = document.createElement("div");
	placeholderEl.style.display = "flex";
	placeholderEl.style.alignItems = "center";
	placeholderEl.style.justifyContent = "center";
	placeholderEl.style.fontSize = "12px";
	placeholderEl.style.color = "rgba(255, 255, 255, 0.6)";
	placeholderEl.style.textAlign = "center";
	placeholderEl.style.padding = "12px";
	placeholderEl.style.pointerEvents = "none";
	placeholderEl.textContent = "点击此处上传，或拖拽 / 粘贴图片";

	imgEl.onload = () => {
		imgEl.style.display = "block";
		placeholderEl.style.display = "none";
		container.style.background = "transparent";
		container.style.border = "none";
	};
	imgEl.onerror = () => {
		setImagePreviewState(node, "");
	};

	container.addEventListener("click", (ev) => {
		ev.stopPropagation();
		const uploadWidget = node.widgets?.find((w) => w.name === "upload");
		uploadWidget?.callback?.();
	});

	container.appendChild(imgEl);
	container.appendChild(placeholderEl);
	node._pixaiImagePreview = { container, imgEl, placeholderEl };

	const domWidget = node.addDOMWidget(
		IMAGE_PREVIEW_WIDGET_NAME,
		"custom",
		container,
		{
			serialize: false,
			hideOnZoom: false,
		}
	);
	domWidget.serialize = false;
	if (domWidget.options) {
		domWidget.options.serialize = false;
	}
	// Having computeLayoutSize enables WidgetGrid 'auto' row sizing so the image
	// scales dynamically when the node is resized.
	domWidget.computeLayoutSize = () => ({ minHeight: 96, minWidth: 160 });
	domWidget.computeSize = (width) => [Math.max(width || 240, 240), 180];

	const idx = node.widgets.indexOf(domWidget);
	if (idx > 0) {
		node.widgets.splice(idx, 1);
		node.widgets.unshift(domWidget);
	}
}

function clampPromptHeight(val) {
	const n = Number(val);
	if (!Number.isFinite(n)) return DEFAULT_PROMPT_HEIGHT;
	return Math.max(MIN_PROMPT_HEIGHT, Math.min(MAX_PROMPT_HEIGHT, Math.round(n)));
}

function makeMiniButton(label, title) {
	const btn = document.createElement("button");
	btn.type = "button";
	btn.textContent = label;
	btn.title = title;
	btn.style.height = "22px";
	btn.style.padding = "0 7px";
	btn.style.borderRadius = "5px";
	btn.style.border = "1px solid rgba(255, 255, 255, 0.14)";
	btn.style.background = "rgba(255, 255, 255, 0.08)";
	btn.style.color = "inherit";
	btn.style.fontSize = "11px";
	btn.style.lineHeight = "20px";
	btn.style.cursor = "pointer";
	btn.style.display = "inline-flex";
	btn.style.alignItems = "center";
	btn.style.justifyContent = "center";
	btn.addEventListener("pointerenter", () => {
		btn.style.background = "rgba(255, 255, 255, 0.16)";
	});
	btn.addEventListener("pointerleave", () => {
		btn.style.background = "rgba(255, 255, 255, 0.08)";
	});
	return btn;
}

function applyPromptHeight(node, newHeight, adjustNodeHeight = false) {
	const state = node?._pixaiPromptBox;
	if (!state) return;
	const clamped = clampPromptHeight(newHeight);
	const oldHeight = state.height;
	const delta = clamped - oldHeight;
	state.height = clamped;
	state.textarea.style.height = `${clamped}px`;
	if (!node.properties) node.properties = {};
	node.properties.promptBoxHeight = clamped;

	if (adjustNodeHeight && delta !== 0 && Array.isArray(node.size)) {
		const targetH = Math.max(360, node.size[1] + delta);
		node.setSize?.([node.size[0], targetH]);
		app.graph?.setDirtyCanvas?.(true, true);
	}
}

function ensureBottomPromptOutputWidget(node) {
	if (node.widgets?.some((w) => w.name === PROMPT_OUTPUT_WIDGET_NAME)) {
		return;
	}

	const initialHeight = clampPromptHeight(node.properties?.promptBoxHeight);
	if (!node.properties) node.properties = {};
	node.properties.promptBoxHeight = initialHeight;

	const wrapper = document.createElement("div");
	wrapper.style.width = "100%";
	wrapper.style.display = "flex";
	wrapper.style.flexDirection = "column";
	wrapper.style.gap = "4px";
	wrapper.style.boxSizing = "border-box";

	const toolbar = document.createElement("div");
	toolbar.style.display = "flex";
	toolbar.style.alignItems = "center";
	toolbar.style.justifyContent = "space-between";
	toolbar.style.gap = "6px";
	toolbar.style.padding = "0 2px";

	const titleEl = document.createElement("span");
	titleEl.textContent = "提示词输出";
	titleEl.style.fontSize = "12px";
	titleEl.style.opacity = "0.82";

	const actions = document.createElement("div");
	actions.style.display = "flex";
	actions.style.alignItems = "center";
	actions.style.gap = "4px";

	const shrinkBtn = makeMiniButton("−", "缩短提示词框高度");
	const growBtn = makeMiniButton("+", "加长提示词框高度");
	const copyBtn = makeMiniButton("复制提示词", "复制提示词到剪贴板");

	actions.appendChild(shrinkBtn);
	actions.appendChild(growBtn);
	actions.appendChild(copyBtn);
	toolbar.appendChild(titleEl);
	toolbar.appendChild(actions);

	const textarea = document.createElement("textarea");
	textarea.readOnly = true;
	textarea.placeholder = "运行节点后在此显示反推提示词...";
	textarea.style.width = "100%";
	textarea.style.height = `${initialHeight}px`;
	textarea.style.boxSizing = "border-box";
	textarea.style.resize = "none";
	textarea.style.overflowY = "auto";
	textarea.style.padding = "8px 10px";
	textarea.style.borderRadius = "6px";
	textarea.style.border = "1px solid rgba(255, 255, 255, 0.14)";
	textarea.style.background = "rgba(0, 0, 0, 0.32)";
	textarea.style.color = "inherit";
	textarea.style.fontFamily =
		"ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace";
	textarea.style.fontSize = "12px";
	textarea.style.lineHeight = "1.5";
	textarea.style.outline = "none";

	textarea.addEventListener(
		"wheel",
		(ev) => {
			if (textarea.scrollHeight > textarea.clientHeight) {
				ev.stopPropagation();
			}
		},
		{ passive: true }
	);

	const grip = document.createElement("div");
	grip.title = "上下拖动可单独调节提示词框长度";
	grip.style.width = "100%";
	grip.style.height = "10px";
	grip.style.cursor = "ns-resize";
	grip.style.display = "flex";
	grip.style.alignItems = "center";
	grip.style.justifyContent = "center";
	grip.style.userSelect = "none";

	const gripPill = document.createElement("div");
	gripPill.style.width = "38px";
	gripPill.style.height = "3px";
	gripPill.style.borderRadius = "999px";
	gripPill.style.background = "rgba(255, 255, 255, 0.28)";
	gripPill.style.transition = "background 120ms ease";
	grip.appendChild(gripPill);

	grip.addEventListener("pointerenter", () => {
		gripPill.style.background = "rgba(255, 255, 255, 0.55)";
	});
	grip.addEventListener("pointerleave", () => {
		gripPill.style.background = "rgba(255, 255, 255, 0.28)";
	});

	let dragging = false;
	let startY = 0;
	let startHeight = initialHeight;

	grip.addEventListener("pointerdown", (ev) => {
		ev.preventDefault();
		ev.stopPropagation();
		dragging = true;
		startY = ev.clientY;
		startHeight = node._pixaiPromptBox?.height ?? initialHeight;
		grip.setPointerCapture?.(ev.pointerId);
	});
	grip.addEventListener("pointermove", (ev) => {
		if (!dragging) return;
		ev.stopPropagation();
		const target = startHeight + (ev.clientY - startY);
		applyPromptHeight(node, target, true);
	});
	const endDrag = (ev) => {
		if (!dragging) return;
		dragging = false;
		ev.stopPropagation();
		try {
			grip.releasePointerCapture?.(ev.pointerId);
		} catch {
			// Ignore if not captured.
		}
	};
	grip.addEventListener("pointerup", endDrag);
	grip.addEventListener("pointercancel", endDrag);

	shrinkBtn.addEventListener("click", (ev) => {
		ev.stopPropagation();
		const cur = node._pixaiPromptBox?.height ?? initialHeight;
		applyPromptHeight(node, cur - PROMPT_HEIGHT_STEP, true);
	});
	growBtn.addEventListener("click", (ev) => {
		ev.stopPropagation();
		const cur = node._pixaiPromptBox?.height ?? initialHeight;
		applyPromptHeight(node, cur + PROMPT_HEIGHT_STEP, true);
	});
	copyBtn.addEventListener("click", async (ev) => {
		ev.stopPropagation();
		const text = textarea.value || "";
		if (!text) return;
		const ok = await copyTextToClipboard(text);
		copyBtn.textContent = ok ? "已复制 ✓" : "复制失败";
		setTimeout(() => {
			copyBtn.textContent = "复制提示词";
		}, 1400);
	});

	wrapper.appendChild(toolbar);
	wrapper.appendChild(textarea);
	wrapper.appendChild(grip);

	node._pixaiPromptBox = {
		wrapper,
		textarea,
		height: initialHeight,
	};

	const domWidget = node.addDOMWidget(
		PROMPT_OUTPUT_WIDGET_NAME,
		"custom",
		wrapper,
		{
			serialize: false,
			hideOnZoom: false,
		}
	);
	domWidget.serialize = false;
	if (domWidget.options) {
		domWidget.options.serialize = false;
	}
	// Keep computeLayoutSize undefined so WidgetGrid uses 'min-content' and
	// resizing the prompt box stays independent of the top image preview.
	domWidget.computeLayoutSize = undefined;
	domWidget.computeSize = (width) => [
		Math.max(width || 240, 240),
		(node._pixaiPromptBox?.height ?? initialHeight) + 42,
	];
}

function bindImageWidgetCallback(node) {
	const imageWidget = node.widgets?.find((w) => w.name === "image");
	if (!imageWidget) return;
	if (!imageWidget._pixaiPreviewHooked) {
		imageWidget._pixaiPreviewHooked = true;
		const origCallback = imageWidget.callback;
		imageWidget.callback = function () {
			const res = origCallback?.apply(this, arguments);
			refreshImagePreviewFromValue(node, imageWidget.value);
			return res;
		};
	}
	refreshImagePreviewFromValue(node, imageWidget.value);
}

function updatePromptOutput(node, message) {
	const state = node?._pixaiPromptBox;
	if (!state) return;
	state.textarea.value = toPreviewText(message?.text);
}

app.registerExtension({
	name: "Comfy.PixaiTaggerONNX",
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData.name !== NODE_ID) {
			return;
		}

		const onConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function () {
			const res = onConfigure?.apply(this, arguments);
			bindImageWidgetCallback(this);
			if (this.properties?.promptBoxHeight != null) {
				applyPromptHeight(this, this.properties.promptBoxHeight, false);
			}
			return res;
		};

		const onExecuted = nodeType.prototype.onExecuted;
		nodeType.prototype.onExecuted = function (message) {
			const res = onExecuted?.apply(this, arguments);
			refreshImagePreviewFromOutput(this, message);
			updatePromptOutput(this, message);
			return res;
		};
	},
	nodeCreated(node) {
		if (node?.constructor?.comfyClass !== NODE_ID) {
			return;
		}
		node.hideOutputImages = true;
		ensureTopImagePreviewWidget(node);
		ensureBottomPromptOutputWidget(node);
		bindImageWidgetCallback(node);

		const [w, h] = node.size || [380, 0];
		node.setSize?.([Math.max(w, 380), Math.max(h, 680)]);
	},
	onNodeOutputsUpdated(nodeOutputs) {
		const nodes = app.graph?._nodes;
		if (!Array.isArray(nodes) || !nodeOutputs) return;
		for (const node of nodes) {
			const isTarget =
				node?.comfyClass === NODE_ID || node?.type === NODE_ID;
			if (!isTarget) continue;
			const out = nodeOutputs[node.id] ?? nodeOutputs[String(node.id)];
			if (!out) continue;
			if ("images" in out) {
				refreshImagePreviewFromOutput(node, out);
			}
			if ("text" in out) {
				updatePromptOutput(node, out);
			}
		}
	},
});

const $ = (id) => document.getElementById(id);
const photo = $("photo");
const state = { image: null, crop: null, condition: "none" };
let latest = 0;
let timer;

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// --- photo and crop -----------------------------------------------------------

function draw() {
  const { image, crop } = state;
  const ctx = photo.getContext("2d");
  ctx.drawImage(image, 0, 0, photo.width, photo.height);
  ctx.fillStyle = "rgb(27 42 58 / 60%)";
  ctx.beginPath();
  ctx.rect(0, 0, photo.width, photo.height);
  ctx.rect(crop.x, crop.y, crop.size, crop.size);
  ctx.fill("evenodd");
  ctx.strokeStyle = "#f4b400";
  ctx.lineWidth = Math.max(2, photo.width / 250);
  ctx.strokeRect(crop.x, crop.y, crop.size, crop.size);
}

async function show(blob) {
  let image;
  try {
    image = await createImageBitmap(blob);
  } catch {
    return fail("This file could not be opened as an image.");
  }
  state.image = image;
  // Small dataset images are enlarged, so the selection is easy to drag.
  const scale = Math.min(1, 1000 / Math.max(image.width, image.height)) * (image.width < 300 ? 300 / image.width : 1);
  photo.width = Math.round(image.width * scale);
  photo.height = Math.round(image.height * scale);
  const size = Math.min(photo.width, photo.height);
  state.crop = { x: (photo.width - size) / 2, y: (photo.height - size) / 2, size };
  $("empty").hidden = true;
  draw();
  predictSoon(0);
}

function position(event) {
  const box = photo.getBoundingClientRect();
  return {
    x: Math.min(photo.width, Math.max(0, ((event.clientX - box.left) / box.width) * photo.width)),
    y: Math.min(photo.height, Math.max(0, ((event.clientY - box.top) / box.height) * photo.height)),
  };
}

let start = null;
photo.addEventListener("pointerdown", (event) => {
  if (!state.image) return;
  photo.setPointerCapture(event.pointerId);
  start = position(event);
});
photo.addEventListener("pointermove", (event) => {
  if (!start) return;
  const now = position(event);
  const right = now.x >= start.x, down = now.y >= start.y;
  const room = Math.min(right ? photo.width - start.x : start.x, down ? photo.height - start.y : start.y);
  const size = Math.min(room, Math.max(Math.abs(now.x - start.x), Math.abs(now.y - start.y)));
  if (size < photo.width / 40) return; // ignore a plain click
  state.crop = { x: right ? start.x : start.x - size, y: down ? start.y : start.y - size, size };
  draw();
  predictSoon();
});
for (const type of ["pointerup", "pointercancel"]) photo.addEventListener(type, () => (start = null));

function cropped() {
  const { image, crop } = state;
  const ratio = image.width / photo.width;
  const side = Math.max(1, Math.round(Math.min(512, crop.size * ratio)));
  const canvas = el("canvas", { width: side, height: side });
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, crop.x * ratio, crop.y * ratio, crop.size * ratio, crop.size * ratio, 0, 0, side, side);
  // toBlob can wait up to a second for the browser to be idle. This does not.
  return fetch(canvas.toDataURL("image/png")).then((response) => response.blob());
}

// --- answer -------------------------------------------------------------------

function fail(message) {
  latest += 1;
  $("answer").replaceChildren(el("p", { className: "error", textContent: message }));
  $("views").hidden = true;
}

function predictSoon(wait = 120) {
  clearTimeout(timer);
  if (state.image) timer = setTimeout(predict, wait);
}

async function predict() {
  const turn = ++latest;
  const body = new FormData();
  body.append("file", await cropped(), "sign.png");
  body.append("condition", state.condition);
  body.append("severity", $("severity").value);
  let result;
  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Something went wrong");
  } catch (error) {
    if (turn === latest) fail(error instanceof TypeError ? "Cannot reach the server." : error.message);
    return;
  }
  if (turn === latest) await render(result, turn);
}

const percent = (p) => (p > 0.999 ? "over 99.9%" : `${(p * 100).toFixed(1)}%`);

async function render(result, turn) {
  const best = result.top[0];
  const heading = el("div", { className: result.sure ? "" : "unsure" },
    el("p", { className: "name", textContent: result.sure ? best.label : "Not sure" }),
    el("p", { className: "note", textContent: result.sure
      ? `${percent(best.probability)} confident`
      : `Best guess is ${best.label}, but it needs ${percent(result.threshold)} confidence to answer.` }));
  const bars = el("ul", { className: "bars" }, ...result.top.map((item) => {
    const fill = el("div", { className: "fill" });
    fill.style.width = `${item.probability * 100}%`;
    return el("li", {}, el("span", { textContent: item.label }), el("span", { textContent: percent(item.probability) }),
      el("div", { className: "track" }, fill));
  }));

  const seen = el("img", { src: result.seen, alt: "" });
  await seen.decode();
  if (turn !== latest) return;
  $("answer").replaceChildren(heading, bars);
  $("views").hidden = false;
  for (const id of ["seen", "heat"]) $(id).getContext("2d").drawImage(seen, 0, 0, 288, 288);

  // Draw the 6x6 map as a small image and let the browser smooth it.
  const side = result.heat.length;
  const small = el("canvas", { width: side, height: side });
  const ctx = small.getContext("2d");
  const pixels = ctx.createImageData(side, side);
  result.heat.flat().forEach((value, i) => pixels.data.set([12, 20, 40, 225 * (1 - value)], i * 4));
  ctx.putImageData(pixels, 0, 0);
  $("heat").getContext("2d").drawImage(small, 0, 0, 288, 288);
}

// --- controls -----------------------------------------------------------------

function choose(file) {
  if (!file) return;
  document.querySelectorAll(".samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  show(file);
}
$("file").addEventListener("change", (event) => {
  choose(event.target.files[0]);
  event.target.value = "";
});
const drop = $("drop");
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  choose(event.dataTransfer.files[0]);
});
$("severity").addEventListener("input", (event) => {
  $("severity-value").textContent = `${Math.round(event.target.value * 100)}%`;
  predictSoon();
});

const info = await (await fetch("/api/info")).json();
for (const name of ["none", ...info.conditions]) {
  const label = name === "none" ? "As it is" : name.replace("_", " ").replace(/^./, (c) => c.toUpperCase());
  const button = el("button", { type: "button", textContent: label });
  button.setAttribute("aria-pressed", String(name === "none"));
  button.addEventListener("click", () => {
    state.condition = name;
    $("severity").disabled = name === "none";
    for (const other of $("conditions").children) other.setAttribute("aria-pressed", String(other === button));
    predictSoon(0);
  });
  $("conditions").append(button);
}
if (info.test) $("score").textContent = `${(info.test.accuracy * 100).toFixed(1)}% correct on 12,630 test photos`;
for (let i = 0; i < info.samples; i++) {
  const button = el("button", { type: "button" }, el("img", { src: `/api/samples/${i}.png`, alt: `Sample sign ${i + 1}` }));
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", async () => {
    for (const other of $("samples").children) other.setAttribute("aria-pressed", String(other === button));
    show(await (await fetch(`/api/samples/${i}.png`)).blob());
  });
  $("samples").append(button);
}
$("samples").hidden = info.samples === 0;

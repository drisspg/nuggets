import { initialCrop, maxZoom } from "./crop.js"
import { photoEditor } from "./editor.js"
import { sides, splineWood } from "./sides.js"
import { overlay } from "./overlay.js"
import { lighting } from "./lighting.js"
import { drawings } from "./drawings.js"
import { profile } from "./profile.js"
import { prints, woods, render } from "./art.js"
import { independent, layout, tolerance } from "./geometry.js"
const $ = (id) => document.getElementById(id)
const defaults = {
  width: 16,
  height: 20,
  face: 1.125,
  depth: 1,
  rabbet: 0.375,
  recess: 0.625,
  gap: 0.0625,
  border: 2,
  overlap: 0.125,
  glass: 0.09375,
  board: 0.0625,
  paper: 0.012,
  back: 0.125,
  spacer: 0,
  wood: 0,
  art: 0,
  basis: independent,
  mount: 0,
  mm: 0,
  color: "#f6f1e5",
  ...initialCrop,
  splines: 0,
  kerf: 0.125,
  run: 0.5,
  tilt: 0,
  artWidth: 11.625,
  artHeight: 15.625,
}
const limits = {
  wood: woods.length - 1,
  art: prints.length - 1,
  basis: independent,
  mount: 2,
  mm: 1,
  turn: 3,
  zoom: maxZoom,
  panX: 100,
  panY: 100,
  splines: 3,
}
const keys = Object.keys(defaults)
const optional = ["gap", "overlap", "glass", "board", "back", "spacer", "paper"]
function valid(k, v) {
  if (k === "tilt") return Math.abs(v) <= 45
  if (k === "color") return /^#[0-9a-f]{6}$/i.test(v)
  if (k in limits)
    return (
      (k.startsWith("pan") || Number.isInteger(v)) &&
      v <= limits[k] &&
      v >= (k === "zoom" ? 100 : k.startsWith("pan") ? -100 : 0)
    )
  return Number.isFinite(v) && v < 1000 && v >= (optional.includes(k) ? 0 : 0.001)
}
// Versioned sparse field indices; append new defaults without reordering existing links.
function hash() {
  return (
    "#2" +
    keys
      .map((k, i) =>
        d[k] === defaults[k]
          ? ""
          : "." +
            i.toString(36) +
            (k === "color" ? d[k].slice(1) : Math.round(d[k] * 1e6).toString(36)),
      )
      .join("")
  )
}
function read() {
  const state = { ...defaults }
  const [version, ...fields] = location.hash.slice(1).split(".")
  if (version !== "1" && version !== "2") return state
  if (version === "1") state.basis = 0
  for (const field of fields) {
    const k = keys[parseInt(field[0], 36)]
    const v = k === "color" ? "#" + field.slice(1) : parseInt(field.slice(1), 36) / 1e6
    if (k && valid(k, v)) state[k] = v
  }
  // Open legacy designs with both pairs editable, without changing their cuts.
  if (version === "1" && state.basis !== independent) {
    const g = layout(state)
    if ([...g.glass, ...g.art].every((n) => valid("width", n))) {
      state.basis = independent
      ;[state.width, state.height] = g.glass
      ;[state.artWidth, state.artHeight] = g.art
    }
  }
  return state
}
const cutsRequested = () => new URLSearchParams(location.search).has("cuts")
let d = read(),
  scale = 1,
  yaw = 0,
  pitch = 0,
  plan = cutsRequested()
function number(n) {
  if (d.mm) return +(n * 25.4).toFixed(4)
  for (let den = 1; den <= 64; den *= 2) {
    const num = Math.round(n * den)
    if (Math.abs(num / den - n) < 1e-7)
      return den === 1 ? num : [Math.floor(n), (num % den) + "/" + den].filter(Boolean).join(" ")
  }
  return +n.toFixed(6)
}
const unit = () => (d.mm ? "mm" : "in")
const measure = (n) => number(n) + (d.mm ? " mm" : "″")
const size = (pair) => pair.map(measure).join(" × ")
function parse(s) {
  const m = s.trim().match(/^(?:(\d+)\s+)?(\d+)\/(\d+)$/)
  return m ? Number(m[1] || 0) + m[2] / m[3] : s.trim() ? Number(s) : NaN
}
function fields(id, labels, prefix = "") {
  $(id).replaceChildren()
  for (const [k, title] of Object.entries(labels)) {
    const label = document.createElement("label")
    label.innerHTML =
      title +
      '<span class="entry"><input id="' +
      prefix +
      k +
      '" value="' +
      number(d[k]) +
      '">' +
      unit() +
      "</span>"
    label.dataset.field = k
    const input = label.querySelector("input")
    input.onfocus = () => input.select()
    input.oninput = () => {
      const n = +(parse(input.value) / (d.mm ? 25.4 : 1)).toFixed(6)
      if (valid(k, n)) {
        d[k] = n
        if (prefix && $(k)) $(k).value = number(n)
        update()
      }
      input.setCustomValidity(valid(k, n) ? "" : "Enter a valid length, e.g. 1 1/4 or 1.25.")
    }
    input.onblur = () => {
      if (!input.validity.valid) alert(input.validationMessage)
      input.setCustomValidity("")
      input.value = number(d[k])
    }
    input.onkeydown = (e) => {
      if (e.key === "Enter") input.blur()
      if (["ArrowUp", "ArrowDown"].includes(e.key)) {
        e.preventDefault()
        input.value = parse(input.value) + (e.key === "ArrowUp" ? 1 : -1) * (d.mm ? 1 : 1 / 16)
        input.oninput()
        input.value = number(d[k])
      }
    }
    $(id).append(label)
  }
}
function buttons(id, index) {
  Array.from($(id).children).forEach((el, i) => el.setAttribute("aria-pressed", i === index))
}
function choices(id, data, key) {
  for (const [i, { name, canvas }] of data.entries()) {
    const button = document.createElement("button")
    button.append(canvas, name)
    button.onclick = () => {
      d[key] = i
      if (key === "art") {
        editor.load(null)
        Object.assign(d, initialCrop, { tilt: 0 })
      }
      update()
    }
    $(id).append(button)
  }
}
choices("gallery", prints, "art")
choices("woods", woods, "wood")
$("gallery").insertAdjacentHTML(
  "beforeend",
  '<button id="upload"><span class="upload">+</span>Upload</button>',
)
$("upload").onclick = () => $("file").click()
const editor = photoEditor(update, saveLink)
const palette = {
  Cream: defaults.color,
  White: "#ffffff",
  Linen: "#e4dac7",
  Sand: "#c8b69d",
  Sage: "#a3ad99",
  Slate: "#576875",
  Charcoal: "#373735",
  Black: "#191919",
}
function boardColors() {
  $("mat").insertAdjacentHTML(
    "beforeend",
    `
 <div id="board-colors"><div class="board-title">${d.mount === 1 ? "Backing" : "Board"} color <span id="shade"></span></div>
 <div id="palette" role="group" aria-label="Board color"></div>
 <label id="custom">Custom color<input type="color" id="color"></label></div>`,
  )
  const names = Object.keys(palette)
  function select(color) {
    d.color = color
    $("color").value = color
    const index = names.findIndex((name) => palette[name] === color)
    $("shade").textContent = names[index] ?? color
    buttons("palette", index)
  }
  for (const name of names) {
    const button = document.createElement("button")
    button.title = name
    button.setAttribute("aria-label", name)
    button.style.background = palette[name]
    button.onclick = () => {
      select(palette[name])
      update()
    }
    $("palette").append(button)
  }
  $("color").oninput = (e) => {
    select(e.target.value)
    update({ preview: true })
  }
  $("color").onchange = saveLink
  select(d.color)
}
function controls() {
  buttons("units", d.mm)
  buttons("mount", d.mount)
  buttons("splines", d.splines)
  $("joinery").hidden = !d.splines
  fields("slots", { kerf: "Key thickness", run: "Run along edge" })
  buttons("basis", d.basis)
  basisButtons.forEach((button, i) => button.setAttribute("aria-description", basisHelp(i)))
  $("basis-options").textContent = basisButtons
    .map((button, i) => button.textContent + ": " + basisHelp(i))
    .join("\n\n")
  fields(
    "dims",
    d.basis === independent
      ? {
          width: "Glass width",
          height: "Glass height",
          artWidth: "Artwork width",
          artHeight: "Artwork height",
        }
      : {
          width: ["Glass", "Artwork", "Outside"][d.basis] + " width",
          height: ["Glass", "Artwork", "Outside"][d.basis] + " height",
        },
  )
  fields("profile", {
    face: "Face width",
    depth: "Stock thickness",
    rabbet: "Rabbet width",
    recess: "Rabbet depth",
    gap: "Clearance / side",
  })
  $("profile").insertAdjacentHTML("afterbegin", '<div id="section"></div>')
  $("section").onclick = (e) => {
    const key = e.target.closest("[data-key]")?.dataset.key
    if (key) $(key).focus()
  }
  const mat = {}
  if (d.mount !== 1 && d.basis !== independent) mat.border = "Visible border"
  if (d.mount === 0) mat.overlap = "Print overlap / side"
  fields("mat", mat)
  if (d.mount !== 1 || d.basis === independent) boardColors()
  fields("stack", {
    glass: "Glass",
    paper: "Print",
    ...(d.mount === 1 ? {} : { board: "Mat board" }),
    back: "Backing",
    spacer: "Spacer",
  })
  update()
}
// Preview the same design that Apply will commit, without changing the current cuts.
function withBasis(next) {
  const g = layout(d)
  const proposed = { ...d, basis: next }
  if (d.basis === independent && d.mount !== 1) {
    const border = Math.min(...g.borders)
    if (valid("border", border)) proposed.border = border
  }
  const pair = [g.glass, g.art, g.outer, g.glass][next]
  if (pair.every((n) => valid("width", n))) [proposed.width, proposed.height] = pair
  if (next === independent) {
    // If the old border left no room, start with half the available opening.
    ;[proposed.artWidth, proposed.artHeight] = g.art.map((n, i) =>
      valid("width", n) ? n : Math.max(0.001, g.sight[i] / 2),
    )
  } else {
    proposed.artWidth = defaults.artWidth
    proposed.artHeight = defaults.artHeight
  }
  return proposed
}
function basisHelp(i) {
  if (i === independent)
    return "Set glass and artwork separately. The side and top margins can differ."
  const fixed = ["glass size", "artwork size", "frame’s outside size"][i]
  const rule = d.mount === 1 ? "The print matches the glass." : "Use one border on all four sides."
  return "Keep the " + fixed + " fixed. " + rule
}
const basisButtons = Array.from($("basis").children)
$("compare").onclick = () => {
  const options = $("basis-options")
  options.hidden = !options.hidden
  $("compare").setAttribute("aria-expanded", !options.hidden)
}
let pendingBasis
function clearProposal() {
  pendingBasis = undefined
  $("resize").hidden = true
  $("apply-sizes").onclick = null
  $("basis-help").textContent = basisHelp(d.basis)
}
$("keep-sizes").onclick = () => {
  clearProposal()
  basisButtons[d.basis].focus({ preventScroll: true })
}
basisButtons.forEach((button, i) => {
  button.onmouseenter = button.onfocus = () => {
    $("basis-help").textContent = basisHelp(i)
  }
  button.onmouseleave = button.onblur = () => {
    $("basis-help").textContent = basisHelp(pendingBasis ?? d.basis)
  }
  button.onclick = () => {
    clearProposal()
    if (!$("basis-options").hidden) $("compare").click()
    if (i === d.basis) return
    const proposed = withBasis(i)
    const apply = () => {
      d = proposed
      controls()
      button.focus({ preventScroll: true })
    }
    if (d.basis !== independent) return apply()
    const before = layout(d),
      after = layout(proposed)
    const changes = []
    for (const [key, name] of [
      ["art", "Artwork"],
      ["glass", "Glass"],
      ["outer", "Outside"],
    ]) {
      if (before[key].some((n, j) => Math.abs(n - after[key][j]) > tolerance))
        changes.push(name + ": " + size(before[key]) + " → " + size(after[key]))
    }
    if (!changes.length) return apply()
    const reason =
      d.mount === 1
        ? "Match the artwork to the glass"
        : "Use a " + measure(proposed.border) + " border on every side"
    $("resize-summary").textContent = reason + "?\n" + changes.join("\n")
    pendingBasis = i
    $("basis-help").textContent = basisHelp(i)
    $("apply-sizes").onclick = apply
    $("resize").hidden = false
    $("keep-sizes").focus({ preventScroll: true })
    $("resize").scrollIntoView({ block: "nearest" })
  }
})
for (const [id, key] of [
  ["units", "mm"],
  ["mount", "mount"],
  ["splines", "splines"],
]) {
  Array.from($(id).children).forEach(
    (button, i) =>
      (button.onclick = () => {
        if (key === "splines" && i && !d.splines && !plan && !yaw && !pitch) {
          yaw = -32
          pitch = 12
        }
        if (d[key] === i) return
        if (key === "mount" && i === 2) {
          if (d.basis !== independent) d = withBasis(independent)
          if (!d.spacer) d.spacer = 0.125
        }
        d[key] = i
        controls()
      }),
  )
}
function keySummary() {
  const material = splineWood(woods[d.wood]).name
  return (
    4 * d.splines +
    " " +
    material.toLowerCase() +
    " keys · " +
    d.splines +
    " per corner · " +
    measure(d.kerf) +
    " thick · " +
    measure(d.run) +
    " along each edge"
  )
}
function sheet(g) {
  const m = measure
  const rows = [
    ["2 rails", m(g.outer[0]), m(g.sight[0])],
    ["2 stiles", m(g.outer[1]), m(g.sight[1])],
  ]
  const pieces = [
    ["Glass & backing", g.glass],
    ["Print", g.art],
  ]
  if (d.mount !== 1) pieces.push(["Mat board", g.glass])
  if (!d.mount) pieces.push(["Mat window", g.window])
  const f = (150 * d.face) / Math.max(d.face, d.depth),
    h = (f * d.depth) / d.face
  const r = (f * d.rabbet) / d.face,
    b = (h * d.recess) / d.depth
  $("sheet").innerHTML = g.error
    ? "<h1>Check dimensions</h1>" + g.error
    : `
 <article class="overview">
 <div class="sheet-actions"><h1>Cut list</h1><button class="primary" id="print">Print one page</button><button id="print-detail">Print full sheets</button></div>
 <div class="spec">${woods[d.wood].name} · ${size(g.outer)} outside · 45° miters · Drawings not to scale</div>
 <div class="summary-grid">
 <div>
 <table><tr><th>Stock</th><th>Long point</th><th>Short point</th></tr>
 ${rows.map((row) => "<tr>" + row.map((s) => "<td>" + s + "</td>").join("") + "</tr>").join("")}</table>
 <p>Minimum stock: <strong>${m(2 * (g.outer[0] + g.outer[1]))}</strong> before kerf, trimming and waste.</p>
 <table>${pieces.map(([name, pair]) => "<tr><th>" + name + "</th><td>" + size(pair) + "</td></tr>").join("")}</table>
 </div>
 <div class="section-view">
 <h2>Stock section</h2>
 <svg viewBox="0 0 420 185" role="img" aria-label="Cross section, face up, inside edge right">
 <path fill="#ba906b" stroke="#44372c" d="M10 25h${f}v${h - b}h${-r}v${b}H10Z"/>
 <g fill="currentColor" font-size="15"><text x="10" y="16">Face ${m(d.face)}</text>
 <text x="183" y="50">Thickness ${m(d.depth)}</text><text x="183" y="80">Rabbet width ${m(d.rabbet)}</text>
 <text x="183" y="110">Rabbet depth ${m(d.recess)}</text><text x="183" y="140">Stack ${m(g.stack)}</text></g></svg>
 <p>Rear opening: ${size(g.sight.map((n) => n + 2 * d.rabbet))}. Allow ${m(d.gap)} clearance per side. Check fit before cutting.</p>
 </div>
 </div>
 ${d.splines ? "<p>" + keySummary() + "</p>" : ""}
 </article>
 <div class="drawing-grid">${drawings(d, g, m, size, splineWood(woods[d.wood]).name)}</div>`
  if (g.error) return
  $("print").onclick = () => window.print()
  $("print-detail").onclick = () => {
    $("sheet").classList.add("full-sheets")
    window.print()
  }
}
window.addEventListener("afterprint", () => $("sheet").classList.remove("full-sheets"))
let offsetX = 0,
  offsetY = 0
let renderer,
  lit = false
$("render").onclick = () => {
  try {
    renderer ??= lighting($("lit"))
    lit = !lit
    $("render").setAttribute("aria-checked", lit)
    update()
  } catch (error) {
    console.error(error)
    alert("Realistic lighting needs WebGL 2. You can still use the standard preview.")
  }
}
function dimensions(g, ratio) {
  refresh(d, g, { plan, lit, yaw, pitch, scale, offsetX, offsetY, ratio })
}
function position() {
  const frame = $("frame")
  const g = layout(d)
  if (g.error || plan) return
  const [w, h] = g.outer
  const ratio = Math.min($("view").clientWidth / w, $("view").clientHeight / h)
  frame.style.width = w * ratio + "px"
  frame.style.height = h * ratio + "px"
  $("side").style.width = $("bottom").style.height = d.depth * ratio + "px"
  const limit = (length, offset) => {
    const max = Math.max(0, length * ratio * (scale - 1) * 0.72)
    return Math.min(max, Math.max(-max, offset))
  }
  offsetX = limit(w, offsetX)
  offsetY = limit(h, offsetY)
  frame.classList.toggle("left-edge", yaw > 0)
  frame.classList.toggle("top-edge", pitch < 0)
  frame.style.translate = offsetX + "px " + offsetY + "px"
  frame.style.scale = scale
  frame.style.transform = "rotateX(" + pitch + "deg) rotateY(" + yaw + "deg)"
  if (lit)
    renderer.draw(
      d,
      g,
      ratio * scale,
      offsetX,
      offsetY + view.offsetTop + (view.clientHeight - $("scene").clientHeight) / 2,
      yaw,
      -pitch,
    )
  dimensions(g, ratio)
  const touch = matchMedia("(pointer: coarse)").matches
  $("gesture").textContent =
    scale > 1
      ? touch
        ? "Drag to pan · Tap % to reset"
        : "Drag to pan · Shift-drag to rotate · Click % to reset"
      : touch
        ? "Drag to rotate · Pinch to zoom"
        : "Drag to rotate · Scroll to zoom · Double-click to reset"
  $("zoom").textContent = Math.round(scale * 100) + "%"
  $("straight").setAttribute("aria-pressed", !yaw && !pitch)
  $("angle").setAttribute("aria-pressed", !!(yaw || pitch))
}
const root = document.documentElement
const theme = $("theme")
theme.setAttribute("aria-pressed", root.dataset.theme === "dark")
theme.onclick = () => {
  const dark = root.dataset.theme !== "dark"
  root.dataset.theme = dark ? "dark" : "light"
  theme.setAttribute("aria-pressed", dark)
  if (lit) position()
  try {
    localStorage.setItem("nuggets-theme", root.dataset.theme)
  } catch {
    // The toggle still works when the browser blocks storage.
  }
}
function saveLink() {
  const link = hash()
  const url = new URL(location.href)
  if (plan && !url.searchParams.has("cuts")) url.search += url.search ? "&cuts" : "cuts"
  if (!plan && url.searchParams.has("cuts")) url.searchParams.delete("cuts")
  url.hash = link === "#2" ? "" : link
  if (url.href !== location.href) history.replaceState(null, "", url)
}
function sizingSummary(g) {
  if (d.basis !== independent)
    return d.basis === 1 ? "Glass: " + size(g.glass) : "Artwork: " + size(g.art)
  if (d.mount === 1) {
    return g.borders
      .map((n, i) => {
        const edge = i ? "Top/bottom" : "Sides"
        if (n === 0) return edge + ": flush with opening"
        return (
          edge + ": " + measure(Math.abs(n)) + (n < 0 ? " of print hidden" : " of backing visible")
        )
      })
      .join("\n")
  }
  const [side, top] = g.borders.map(measure)
  const opening = d.mount === 0 ? "Mat window: " + size(g.window) + "\n" : ""
  return opening + "Visible border: " + side + " sides · " + top + " top/bottom"
}
function update({ preview = false } = {}) {
  clearProposal()
  // Continuous drags write the URL once on release, not on each pointer move.
  if (!preview) saveLink()
  const g = layout(d)
  $("section").innerHTML = profile(d, woods[d.wood])
  if (d.splines) $("keys").textContent = keySummary()
  buttons("woods", d.wood)
  const photo = editor.sync(d, g)
  buttons("gallery", photo ? prints.length : d.art)
  $("warning").textContent = g.error
  $("margins").hidden = !!g.error
  if (!g.error) $("margins").textContent = sizingSummary(g)
  $("frame").hidden = !!g.error || lit
  $("lit").hidden = !lit || !!g.error
  $("size").textContent = g.error ? "Check dimensions" : size(g.outer) + "  ·  Outside"
  if (plan || g.error) dimensions(g)
  if (plan) return sheet(g)
  if (g.error) return
  sides(d, g, woods[d.wood])
  render(
    $("front"),
    photo ? d : { ...d, ...initialCrop, tilt: 0 },
    g,
    photo || prints[d.art].canvas,
  )
  if (lit) renderer.upload($("front"), woods[d.wood].image)
  position()
}
function syncView() {
  $("sheet").hidden = !plan
  $("scene").hidden = plan
  $("studio").setAttribute("aria-pressed", !plan)
  $("cuts").setAttribute("aria-pressed", plan)
}
function show(value) {
  plan = value
  syncView()
  window.scrollTo(0, 0)
  update()
}
$("cuts").onclick = () => show(true)
$("studio").onclick = () => show(false)
$("angle").onclick = () => {
  yaw = -28
  pitch = 10
  position()
}
$("inspect").onclick = () => {
  yaw = -48
  pitch = 0
  scale = 3.5
  if (plan) show(false)
  const g = layout(d)
  const [w, h] = g.outer
  const ratio = Math.min(view.clientWidth / w, view.clientHeight / h)
  offsetX = -w * ratio * 1.05
  offsetY = h * ratio * 1.56
  position()
}
$("straight").onclick = () => {
  yaw = pitch = 0
  position()
}
const view = $("view")
$("scene").ondblclick = (e) => {
  if (e.target.closest("button, input, label")) return
  offsetX = offsetY = yaw = pitch = 0
  scale = 1
  position()
}
function zoomTo(value, x = 0, y = 0) {
  const next = Math.max(0.5, Math.min(5, value))
  offsetX = x + ((offsetX - x) * next) / scale
  offsetY = y + ((offsetY - y) * next) / scale
  scale = next
  position()
}
$("plus").onclick = () => zoomTo(scale + 0.25)
$("minus").onclick = () => zoomTo(scale - 0.25)
$("zoom").onclick = () => zoomTo(1)
view.onwheel = (e) => {
  e.preventDefault()
  const rect = view.getBoundingClientRect()
  const delta = e.deltaY * (e.deltaMode === 1 ? 16 : 1)
  zoomTo(
    scale * Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.002)),
    e.clientX - rect.x - rect.width / 2,
    e.clientY - rect.y - rect.height / 2,
  )
}
const pointers = new Map()
view.onpointerdown = (e) => {
  view.setPointerCapture(e.pointerId)
  pointers.set(e.pointerId, e)
}
view.onlostpointercapture = (e) => pointers.delete(e.pointerId)
view.onpointermove = (e) => {
  const prev = pointers.get(e.pointerId)
  if (!prev) return
  pointers.set(e.pointerId, e)
  if (pointers.size === 2) {
    const other = [...pointers.values()].find((p) => p.pointerId !== e.pointerId)
    const distance = (p) => Math.hypot(p.clientX - other.clientX, p.clientY - other.clientY)
    if (distance(prev)) zoomTo((scale * distance(e)) / distance(prev))
    return
  }
  const dx = e.clientX - prev.clientX,
    dy = e.clientY - prev.clientY
  if (scale > 1 && !e.shiftKey) {
    offsetX += dx
    offsetY += dy
  } else {
    yaw = Math.max(-65, Math.min(65, yaw + dx / 4))
    pitch = Math.max(-45, Math.min(45, pitch - dy / 4))
  }
  position()
}
$("reset").onclick = () => {
  d = { ...defaults }
  editor.load(null)
  scale = 1
  yaw = pitch = 0
  controls()
}
$("share").onclick = async () => {
  saveLink()
  try {
    await navigator.clipboard.writeText(location.href)
    $("share").lastChild.textContent = "Copied!"
    setTimeout(() => ($("share").lastChild.textContent = "Share"), 1800)
  } catch {
    prompt("Copy design link (no uploaded artwork)", location.href)
  }
}
$("share").title = "Copy design link • uploaded artwork stays private"
window.onpopstate = () => {
  plan = cutsRequested()
  syncView()
  d = read()
  editor.load(null)
  controls()
}
const refresh = overlay({ fields, number, update })
new ResizeObserver(position).observe($("view"))
syncView()
controls()

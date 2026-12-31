import { cropBox, dragCrop, drawLeveled, initialCrop, maxZoom } from "./crop.js"
import { cutout } from "./cutout.js"

const $ = (id) => document.getElementById(id)

// Keep the original bitmap and optional mask local. Only crop values enter the design link.
export function photoEditor(update, saveLink) {
  const stage = $("crop-stage"),
    selection = $("crop-box"),
    preview = $("crop-photo")
  const sliders = ["zoom", "panX", "panY"]
  $("crop-zoom").max = maxZoom
  let photo, masked, drawn, rotation, tilt, design, box, drag
  let pending
  function load(image) {
    pending = null
    if (photo) Object.assign(design, initialCrop, { tilt: 0 })
    photo?.close()
    photo = image
    masked = drawn = drag = null
    $("strength").value = 35
    $("adjust-mask").hidden = true
    $("crop").hidden = !image
  }
  $("file").onchange = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    e.target.value = ""
    pending = file
    let image
    try {
      image = await createImageBitmap(file)
    } catch {
      if (pending === file) alert("Try a JPEG, PNG or WebP image.")
      return
    }
    if (pending !== file) return image.close()
    load(image)
    update()
  }
  $("rotate").onclick = () => {
    design.turn = (design.turn + 1) % 4
    update()
  }
  $("clear").onclick = () => {
    Object.assign(design, initialCrop, { tilt: 0 })
    update()
  }
  $("crop-done").onclick = () => {
    const artwork = stage.closest("details")
    artwork.open = false
    artwork.querySelector("summary").focus()
  }
  for (const k of sliders) {
    const input = $("crop-" + k)
    input.oninput = () => {
      design[k] = +input.value
      update({ preview: true })
    }
    input.onchange = saveLink
  }
  for (const id of ["tilt", "tilt-value"]) {
    const input = $(id)
    input.oninput = () => {
      if (!input.value || !Number.isFinite(+input.value)) return
      design.tilt = Math.round(Math.max(-45, Math.min(45, +input.value)) * 10) / 10
      update({ preview: true })
    }
    input.onchange = () => {
      input.value = design.tilt
      saveLink()
    }
  }
  $("level").onclick = () => {
    design.tilt = 0
    update()
  }
  $("float-photo").onclick = () => $("mount").lastElementChild.click()
  function removeBackground() {
    masked = cutout(photo, +$("strength").value)
    $("mask-status").textContent = masked
      ? ""
      : "No clear edge found. Adjust the tolerance or try a plainer backdrop."
    update()
  }
  $("remove-bg").onclick = () => {
    $("adjust-mask").hidden = !$("adjust-mask").hidden
    if (!$("adjust-mask").hidden) removeBackground()
    else {
      masked = null
      update()
    }
  }
  $("strength").oninput = removeBackground

  function point(e) {
    const r = stage.getBoundingClientRect()
    return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height }
  }
  stage.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0 || !box) return
    const corner = e.target.dataset.corner
    const start = point(e)
    const anchor = corner
      ? {
          x: box.x + (corner.includes("w") ? box.w : 0),
          y: box.y + (corner.includes("n") ? box.h : 0),
        }
      : start
    drag = { anchor, start, box, zoom: design.zoom, move: e.target.id === "crop-move" }
    stage.setPointerCapture(e.pointerId)
  }
  stage.onpointermove = (e) => {
    if (!drag || !stage.hasPointerCapture(e.pointerId)) return
    const p = point(e)
    if (Math.hypot(p.x - drag.start.x, p.y - drag.start.y) < 0.01) return
    Object.assign(design, dragCrop(drag.box, drag.zoom, drag.anchor, p, drag.move))
    update({ preview: true })
  }
  stage.onlostpointercapture = () => {
    drag = null
    saveLink()
  }

  function sync(d, g) {
    design = d
    if (!photo) return null
    const floating = d.mount === 2
    $("float-photo").hidden = floating
    $("background").hidden = !floating
    $("remove-bg").textContent = $("adjust-mask").hidden
      ? "Remove background"
      : "Restore background"
    const image = (floating && masked) || photo
    if (image !== drawn || d.turn !== rotation || d.tilt !== tilt) {
      const scale = Math.min(1, 900 / Math.max(image.width, image.height))
      const w = Math.max(1, Math.round(image.width * scale)),
        h = Math.max(1, Math.round(image.height * scale))
      preview.width = d.turn % 2 ? h : w
      preview.height = d.turn % 2 ? w : h
      drawLeveled(preview.getContext("2d"), image, d, preview.width, preview.height)
      drawn = image
      rotation = d.turn
      tilt = d.tilt
    }
    for (const k of sliders) $("crop-" + k).value = d[k]
    $("crop-percent").textContent = d.zoom + "%"
    $("tilt").value = d.tilt
    if (document.activeElement !== $("tilt-value")) $("tilt-value").value = d.tilt
    box = g.error ? null : cropBox(image, g.art, d)
    selection.hidden = !box
    if (box)
      Object.assign(selection.style, {
        left: box.x * 100 + "%",
        top: box.y * 100 + "%",
        width: box.w * 100 + "%",
        height: box.h * 100 + "%",
      })
    return image
  }
  return { load, sync }
}

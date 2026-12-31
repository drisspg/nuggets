import { independent } from "./geometry.js"

export function overlay({ fields, number, update }) {
  const view = document.getElementById("view")
  const scene = document.getElementById("scene")
  const toggle = document.getElementById("dimensions-toggle")

  const plane = document.createElement("div")
  plane.className = "dimension-plane"
  const panel = document.createElement("div")
  panel.id = "dimension-overlay"
  panel.hidden = true
  view.append(plane, panel)
  const markers = {}
  for (const key of ["width", "height", "face", "border", "artWidth", "artHeight"]) {
    const marker = document.createElement("span")
    plane.append(marker)
    markers[key] = marker
  }

  let enabled = false,
    signature = ""
  function setEnabled(value) {
    enabled = value
    toggle.setAttribute("aria-pressed", enabled)
    panel.hidden = !enabled
    if (enabled) update()
  }
  toggle.onclick = () => setEnabled(!enabled)
  document.addEventListener("keydown", (event) => {
    if (
      scene.hidden ||
      event.key.toLowerCase() !== "d" ||
      event.repeat ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey ||
      event.shiftKey ||
      event.defaultPrevented ||
      event.target.closest(
        "input, textarea, select, [contenteditable]:not([contenteditable=false])",
      )
    )
      return
    event.preventDefault()
    setEnabled(!enabled)
  })
  for (const type of ["pointerdown", "pointermove", "wheel"]) {
    panel.addEventListener(type, (event) => event.stopPropagation())
  }

  return (d, g, { plan, lit, yaw, pitch, scale, offsetX, offsetY, ratio }) => {
    if (!enabled) return
    const nextSignature = `${d.mm}:${d.mount}:${d.basis}`
    if (signature !== nextSignature) {
      const basis = ["Glass", "Print", "Outside", "Glass"][d.basis]
      fields(
        "dimension-overlay",
        {
          width: basis + " width",
          height: basis + " height",
          face: "Face width",
          ...(d.basis === independent
            ? { artWidth: "Art width", artHeight: "Art height" }
            : d.mount === 1
              ? {}
              : { border: "Visible border" }),
        },
        "overlay-",
      )
      signature = nextSignature
    }
    const labels = panel.querySelectorAll("label")
    if (plan || !Number.isFinite(ratio) || g.error) {
      for (const label of labels) label.hidden = !label.contains(document.activeElement)
      return
    }

    const [w, h] = g.outer
    const a = (yaw * Math.PI) / 180,
      b = (pitch * Math.PI) / 180
    const transform = lit
      ? `matrix(${Math.cos(a)}, ${Math.sin(b) * Math.sin(a)}, 0, ${Math.cos(b)}, 0, 0)`
      : `rotateX(${pitch}deg) rotateY(${yaw}deg)`
    Object.assign(plane.style, {
      width: w * ratio + "px",
      height: h * ratio + "px",
      marginLeft: (-w * ratio) / 2 + "px",
      marginTop: (-h * ratio) / 2 + "px",
      translate: `${offsetX}px ${offsetY}px`,
      scale,
      transform,
    })
    const size = [g.glass, g.art, g.outer, g.glass][d.basis]
    const anchors = {
      width: [w / 2, (h - size[1]) / 2],
      height: [(w - size[0]) / 2, h / 2],
      face: [w - d.face / 2, h * (d.basis === independent ? 0.82 : 0.65)],
      artWidth: [w / 2, (h + g.art[1]) / 2],
      artHeight: [(w + g.art[0]) / 2, h * 0.4],
      border: [w / 2, h - d.face - d.border / 2],
    }
    for (const [key, [x, y]] of Object.entries(anchors)) {
      markers[key].style.left = (100 * x) / w + "%"
      markers[key].style.top = (100 * y) / h + "%"
    }
    const viewRect = view.getBoundingClientRect()
    const sceneRect = scene.getBoundingClientRect()
    const top =
      Math.max(
        scene.querySelector(".scene-tools").getBoundingClientRect().bottom,
        document.getElementById("size").getBoundingClientRect().bottom,
      ) + 5
    const bottom = scene.querySelector(".toolbar").getBoundingClientRect().top - 4
    for (const label of labels) {
      const key = label.dataset.field
      const marker = markers[key].getBoundingClientRect()
      const inView =
        marker.x >= sceneRect.left &&
        marker.x <= sceneRect.right &&
        marker.y >= sceneRect.top &&
        marker.y <= sceneRect.bottom
      label.hidden = !inView && !label.contains(document.activeElement)
      if (label.hidden) continue
      const input = label.querySelector("input")
      if (input !== document.activeElement) input.value = number(d[key])
      const halfWidth = label.offsetWidth / 2,
        halfHeight = label.offsetHeight / 2
      const clamp = (value, low, high) => Math.max(low, Math.min(high, value))
      label.style.left =
        clamp(marker.x, sceneRect.left + halfWidth, sceneRect.right - halfWidth) -
        viewRect.left +
        "px"
      label.style.top = clamp(marker.y, top + halfHeight, bottom - halfHeight) - viewRect.top + "px"
    }
  }
}

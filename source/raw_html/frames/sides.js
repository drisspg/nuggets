import { woods } from "./art.js"

// These canvases are also the exterior textures for the ray-traced preview.
function surface(id) {
  const canvas = document.createElement("canvas")
  canvas.style.cssText = "display:block;width:100%;height:100%"
  document.getElementById(id).append(canvas)
  return canvas
}

export const side = surface("side")
export const bottom = surface("bottom")

export function splineWood(wood) {
  const contrast = wood.name === "Walnut" || wood.name === "Ebonized" ? "Maple" : "Walnut"
  return woods.find(({ name }) => name === contrast)
}

export function sides(d, g, wood) {
  const stock = wood.image
  const inlay = splineWood(wood).image
  for (const [i, canvas] of [bottom, side].entries()) {
    const length = g.outer[i]
    const strip = Math.min(stock.height, (stock.width * d.depth) / length)
    const thickness = Math.max(1, Math.round(strip))
    canvas.width = i ? thickness : stock.width
    canvas.height = i ? stock.width : thickness
    const c = canvas.getContext("2d")
    // Draw both boards in inches, with x along the grain and y front to back.
    if (i) c.transform(0, 1, 1, 0, 0, 0)
    c.scale(stock.width / length, thickness / d.depth)
    const y = ((stock.height - strip) * (2 - i)) / 3
    c.drawImage(stock, 0, y, stock.width, strip, 0, 0, length, d.depth)
    if (!d.splines) continue

    // Turn the insert grain across the joint.
    c.transform(0, 1, 1, 0, 0, 0)
    const scale = Math.min(stock.width / length, inlay.height / d.run, inlay.width / d.kerf)
    const w = d.kerf * scale
    const h = d.run * scale
    for (let j = 1; j <= d.splines; j++) {
      const z = (d.depth * j) / (d.splines + 1) - d.kerf / 2
      const x = ((inlay.width - w) * j) / (d.splines + 1)
      for (const end of [0, length - d.run]) {
        c.drawImage(inlay, x, (inlay.height - h) / 2, w, h, z, end, d.kerf, d.run)
      }
    }
  }
}

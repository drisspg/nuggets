// Segment at a bounded resolution so phone photos do not allocate full-size masks.
const MAX_SIDE = 1600

/** Remove an edge-connected, approximately flat backdrop from a photo.
 * Returns null when the backdrop or the remaining foreground is too small.
 */
export function cutout(image, tolerance = 35) {
  const scale = Math.min(1, MAX_SIDE / Math.max(image.width, image.height))
  const width = Math.max(1, Math.round(image.width * scale))
  const height = Math.max(1, Math.round(image.height * scale))
  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext("2d", { willReadFrequently: true })
  ctx.drawImage(image, 0, 0, width, height)
  const pixels = ctx.getImageData(0, 0, width, height).data
  const count = width * height

  // The median edge color is robust to artwork crossing part of the border.
  const edges = [[], [], []]
  const sample = (x, y) => {
    const i = (y * width + x) * 4
    for (let c = 0; c < 3; c++) edges[c].push(pixels[i + c])
  }
  const step = Math.max(1, Math.floor((width + height) / 1000))
  for (let x = 0; x < width; x += step) {
    sample(x, 0)
    sample(x, height - 1)
  }
  for (let y = 0; y < height; y += step) {
    sample(0, y)
    sample(width - 1, y)
  }
  const background = edges.map((channel) => {
    channel.sort((a, b) => a - b)
    return channel[Math.floor(channel.length / 2)]
  })
  const threshold = 8 + Math.max(1, Math.min(100, tolerance)) * 1.1
  const limit = threshold * threshold * 3
  const mask = new Uint8Array(count)
  const queue = new Uint32Array(count)
  let head = 0
  let tail = 0
  const visit = (index) => {
    if (mask[index]) return
    const i = index * 4
    const dr = pixels[i] - background[0]
    const dg = pixels[i + 1] - background[1]
    const db = pixels[i + 2] - background[2]
    if (dr * dr + dg * dg + db * db > limit) return
    mask[index] = 1
    queue[tail++] = index
  }
  for (let x = 0; x < width; x++) {
    visit(x)
    visit((height - 1) * width + x)
  }
  for (let y = 0; y < height; y++) {
    visit(y * width)
    visit(y * width + width - 1)
  }
  while (head < tail) {
    const index = queue[head++]
    const x = index % width
    if (x > 0) visit(index - 1)
    if (x + 1 < width) visit(index + 1)
    if (index >= width) visit(index - width)
    if (index + width < count) visit(index + width)
  }
  if (tail < count * 0.01 || count - tail < count * 0.01) return null

  const matte = document.createElement("canvas")
  matte.width = width
  matte.height = height
  const matteCtx = matte.getContext("2d")
  const alpha = matteCtx.createImageData(width, height)
  for (let i = 0; i < count; i++) alpha.data[i * 4 + 3] = mask[i] ? 0 : 255
  matteCtx.putImageData(alpha, 0, 0)
  // A small blur softens the hard segmentation without changing the source colors.
  ctx.globalCompositeOperation = "destination-in"
  ctx.filter = "blur(1px)"
  ctx.drawImage(matte, 0, 0)
  return canvas
}

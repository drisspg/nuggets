// Crop coordinates are fractions of the rotated photo. The print, not the mat
// opening, fixes the aspect ratio; mat overlap hides the edges after cropping.
export const maxZoom = 1000
export const initialCrop = { turn: 0, zoom: 100, panX: 0, panY: 0 }
export function cropBox(image, [width, height], { turn, zoom, panX, panY }) {
  const aspect = turn % 2 ? image.height / image.width : image.width / image.height
  const ratio = width / height / aspect
  const w = (Math.min(1, ratio) * 100) / zoom
  const h = (Math.min(1, 1 / ratio) * 100) / zoom
  return { x: ((1 - w) * (100 - panX)) / 200, y: ((1 - h) * (100 - panY)) / 200, w, h }
}

// The leveled viewport retains the quarter-turned aspect and fits inside the
// rotated photo, so every crop position remains free of exposed corners.
export function drawLeveled(ctx, image, { turn, tilt }, width, height) {
  const angle = ((tilt || 0) * Math.PI) / 180
  const [w, h] = turn % 2 ? [image.height, image.width] : [image.width, image.height]
  const shrink = Math.cos(angle) + Math.abs(Math.sin(angle)) * Math.max(w / h, h / w)
  ctx.save()
  ctx.translate(width / 2, height / 2)
  ctx.scale((width * shrink) / w, (height * shrink) / h)
  ctx.rotate((turn * Math.PI) / 2 + angle)
  ctx.drawImage(image, -image.width / 2, -image.height / 2)
  ctx.restore()
}

export function dragCrop(box, zoom, anchor, point, move) {
  const dx = point.x - anchor.x,
    dy = point.y - anchor.y
  const pan = (start, length) =>
    length >= 1 ? 0 : Math.min(100, Math.max(-100, 100 - (200 * start) / (1 - length)))
  if (move) return { panX: pan(box.x + dx, box.w), panY: pan(box.y + dy, box.h) }
  const roomX = dx < 0 ? anchor.x : 1 - anchor.x
  const roomY = dy < 0 ? anchor.y : 1 - anchor.y
  const scale = Math.min(
    Math.max(Math.abs(dx) / box.w, Math.abs(dy) / box.h),
    roomX / box.w,
    roomY / box.h,
  )
  const next = Math.min(maxZoom, Math.max(100, Math.round(zoom / scale)))
  const w = (box.w * zoom) / next,
    h = (box.h * zoom) / next
  return {
    zoom: next,
    panX: pan(dx < 0 ? anchor.x - w : anchor.x, w),
    panY: pan(dy < 0 ? anchor.y - h : anchor.y, h),
  }
}

// Undo the display rotation to sample the cropped region directly, so float
// shadows follow the cropped alpha without a full-size intermediate canvas.
export function sourceRect(image, art, d) {
  let { x, y, w, h } = cropBox(image, art, d)
  for (let i = 0; i < d.turn; i++) [x, y, w, h] = [y, 1 - x - w, h, w]
  return [x * image.width, y * image.height, w * image.width, h * image.height]
}

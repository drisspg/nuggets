import { cropBox, drawLeveled, sourceRect } from "./crop.js"

// Seeded textures keep the same grain and skyline as the frame changes size.
function surface(w, h, paint, noise) {
  const canvas = document.createElement("canvas")
  canvas.width = w
  canvas.height = h
  const c = canvas.getContext("2d")
  let seed = 133
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  paint(c, rand)
  const pixels = c.getImageData(0, 0, w, h)
  for (let i = 0; i < pixels.data.length; i += 4) {
    const n = (rand() + rand() - 1) * noise
    for (let j = 0; j < 3; j++) pixels.data[i + j] += n
  }
  c.putImageData(pixels, 0, 0)
  return canvas
}
export const prints = ["Alpine", "Dune", "Tide"].map((name, i) => {
  const [sky, sun, ...layers] = [
    ["#e9dac1", "#cc552e", "#c6b59d", "#94a2a0", "#668083", "#345464", "#172f37"],
    ["#f1dfbc", "#a44229", "#e7b076", "#cb7d44", "#ac5031", "#873b28", "#432628"],
    ["#b2c9c6", "#f4e3bc", "#779ca3", "#487686", "#295367", "#224055", "#152838"],
  ][i]
  const canvas = surface(
    1000,
    1250,
    (c, r) => {
      c.fillStyle = sky
      c.fillRect(0, 0, 1000, 1250)
      c.fillStyle = sun
      c.beginPath()
      c.arc(i === 1 ? 350 : 640, 355, 146, 0, Math.PI * 2)
      c.fill()
      layers.forEach((color, k) => {
        c.fillStyle = color
        let jitter = 0
        for (let x = 0; x < 1000; x++) {
          jitter = jitter * 0.991 + (r() - 0.5) * (i === 0 ? 7 : 1)
          const phase = x * 0.004 + k * 4
          const y =
            510 +
            k * 142 +
            100 * Math.sin(phase) +
            jitter +
            (i === 0 ? 35 * Math.sin(x * 0.012 + k) + 12 * Math.sin(x * 0.035) : 0)
          c.fillRect(x, y, 1, 1250 - y)
          if (i === 0 && k >= 3 && r() < 0.18) {
            const h = (k === 4 ? 190 : 60) * (0.17 + r() ** 3)
            for (let j = 0; j < h; j += 1.25) {
              const width = (0.02 + r() * 0.15) * j
              c.fillRect(x - width / 2, y - h + j, width, 3)
            }
          }
        }
      })
    },
    42,
  )
  return { name, canvas }
})
// Color-graded CC0 scans from https://polyhaven.com/a/{asset}.
// Use separate strips of each board for the four mitered pieces.
export const woods = await Promise.all(
  [
    ["Walnut", "natural_walnut_veneer"],
    ["Oak", "oak_veneer_01"],
    ["Maple", "white_maple_veneer"],
    ["Ebonized", "black_oak_veneer"],
  ].map(async ([name, asset]) => {
    const image = new Image()
    image.src = "./" + name.toLowerCase() + ".webp"
    await image.decode()
    const canvas = document.createElement("canvas")
    canvas.width = 760
    canvas.height = 420
    canvas.getContext("2d").drawImage(image, 360, 230, 760, 420, 0, 0, 760, 420)
    canvas.title = asset.replaceAll("_", " ")
    return { name, canvas, image }
  }),
)

export function render(canvas, d, g, image) {
  const scale = 1900 / Math.max(g.outer[0], g.outer[1])
  const [w, h] = g.outer.map((n) => Math.round(n * scale))
  canvas.width = w
  canvas.height = h
  const c = canvas.getContext("2d")
  const f = d.face * scale
  c.fillStyle = "#392719"
  c.fillRect(0, 0, w, h)
  for (let i = 0; i < 4; i++) {
    const length = i % 2 ? h : w
    c.save()
    c.translate([0, w, w, 0][i], [0, 0, h, h][i])
    c.rotate((i * Math.PI) / 2)
    c.beginPath()
    c.moveTo(0, 0)
    c.lineTo(length, 0)
    c.lineTo(length - f, f)
    c.lineTo(f, f)
    c.closePath()
    c.clip()
    const grain = woods[d.wood].image
    const strip = Math.min(grain.height / 2, (grain.width * f) / length)
    c.drawImage(grain, 0, ((grain.height - strip) * i) / 3, grain.width, strip, 0, 0, length, f)
    const bevel = c.createLinearGradient(0, 0, 0, f)
    bevel.addColorStop(0, i < 2 ? "#ffedca95" : "#20100070")
    bevel.addColorStop(0.045, "#ffffff00")
    bevel.addColorStop(0.94, "#00000000")
    bevel.addColorStop(1, i < 2 ? "#160800aa" : "#ffedca77")
    c.fillStyle = bevel
    c.fillRect(0, 0, length, f)
    c.strokeStyle = "#1c090464"
    c.lineWidth = 2
    c.stroke()
    c.restore()
  }
  c.beginPath()
  c.rect(f, f, w - 2 * f, h - 2 * f)
  c.clip()
  c.fillStyle = d.color
  c.fillRect(0, 0, w, h)
  const [a, b] = (d.mount === 0 ? g.window : g.art).map((n) => n * scale)
  const x = (w - a) / 2,
    y = (h - b) / 2
  c.save()
  if (d.mount === 2) {
    c.shadowColor = "#26180daa"
    c.shadowBlur = 16
    c.shadowOffsetY = 9
  } else {
    c.beginPath()
    c.rect(x, y, a, b)
    c.clip()
  }
  const [aw, ah] = g.art.map((n) => n * scale)
  if (d.tilt) {
    // Crop before applying the float shadow, which must follow the cropped alpha.
    const cropped = document.createElement("canvas")
    cropped.width = Math.max(1, Math.round(aw))
    cropped.height = Math.max(1, Math.round(ah))
    const ctx = cropped.getContext("2d")
    const box = cropBox(image, g.art, d)
    ctx.translate((-box.x * cropped.width) / box.w, (-box.y * cropped.height) / box.h)
    drawLeveled(ctx, image, d, cropped.width / box.w, cropped.height / box.h)
    c.drawImage(cropped, (w - aw) / 2, (h - ah) / 2, aw, ah)
  } else {
    const [dw, dh] = d.turn % 2 ? [ah, aw] : [aw, ah]
    c.translate(w / 2, h / 2)
    c.rotate((d.turn * Math.PI) / 2)
    c.drawImage(image, ...sourceRect(image, g.art, d), -dw / 2, -dh / 2, dw, dh)
  }
  c.restore()
  function inset(x, y, width, height, blur) {
    c.save()
    c.shadowColor = "#1c110b99"
    c.shadowBlur = blur
    c.shadowOffsetX = blur * 0.4
    c.shadowOffsetY = blur * 0.7
    c.strokeStyle = "#fff9e9"
    c.lineWidth = 50
    c.strokeRect(x - 25, y - 25, width + 50, height + 50)
    c.restore()
  }
  if (d.mount === 0) {
    c.save()
    c.beginPath()
    c.rect(x, y, a, b)
    c.clip()
    inset(x, y, a, b, 5)
    c.restore()
    c.strokeStyle = "#fffdf3"
    c.lineWidth = 3
    c.strokeRect(x, y, a, b)
  }
  inset(f, f, w - 2 * f, h - 2 * f, Math.min(34, (d.depth - d.recess) * scale * 0.7))
}

import test from "node:test"
import assert from "node:assert/strict"
import { cropBox, dragCrop, initialCrop, sourceRect } from "../raw_html/frames/crop.js"
import { layout } from "../raw_html/frames/geometry.js"

const design = {
  width: 16,
  height: 20,
  basis: 0,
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
  spacer: 0.125,
  mount: 0,
}

test("16 × 20 glass leaves 1/16 inch clearance per edge", () => {
  const g = layout(design)
  assert.equal(g.error, "")
  assert.deepEqual(g.sight, [15.375, 19.375])
  assert.deepEqual(g.outer, [17.625, 21.625])
  assert.deepEqual(g.window, [11.375, 15.375])
  assert.deepEqual(g.art, [11.625, 15.625])
})

test("changing the driving measurement preserves the cuts for every mount", () => {
  for (const mount of [0, 1, 2]) {
    const d = { ...design, mount }
    const g = layout(d)
    assert.equal(g.error, "")
    for (const [basis, [width, height]] of [g.glass, g.art, g.outer].entries()) {
      assert.deepEqual(layout({ ...d, basis, width, height }), g)
    }
  }
})

test("reject impossible stock and insufficient depth", () => {
  for (const change of [{ face: 0.375 }, { recess: 0.25 }, { gap: 0.375 }, { width: 3 }]) {
    assert.ok(layout({ ...design, ...change }).error)
  }
})

test("spline slots leave wood between keys, at the rabbet and between opposite ends", () => {
  const d = { ...design, splines: 2, kerf: 0.125, run: 0.5 }
  assert.equal(layout(d).error, "")
  assert.match(layout({ ...d, kerf: 0.34 }).error, /thick/i)
  assert.match(layout({ ...d, run: 1.5 }).error, /rabbet/i)
  assert.match(layout({ ...d, run: 1.25, basis: 2, width: 2.5, mount: 1 }).error, /opposite/i)
  assert.equal(
    layout({
      ...d,
      run: 1.5,
      recess: 0.2,
      splines: 1,
      glass: 0.05,
      back: 0.05,
      mount: 1,
      spacer: 0,
    }).error,
    "",
  )
  assert.equal(layout({ ...d, splines: 0, kerf: 1, run: 2 }).error, "")
})

test("metric rounding cannot turn touching spline cuts into positive clearance", () => {
  const mm = (n) => +(n / 25.4).toFixed(6)
  const d = {
    ...design,
    spacer: 0,
    splines: 3,
    depth: mm(12),
    recess: mm(10),
    kerf: mm(3),
    run: mm(15),
  }
  assert.match(layout(d).error, /thick/i)
  const corner = { ...d, kerf: mm(2), face: mm(20), rabbet: mm(5), run: mm(30) }
  assert.match(layout(corner).error, /rabbet/i)
  assert.equal(layout({ ...corner, run: mm(29.9) }).error, "")
})

test("dragging or moving the crop preserves print proportions and stays inside the photo", () => {
  const image = { width: 1200, height: 800 },
    print = [3, 4]
  const start = cropBox(image, print, initialCrop)
  const drag = dragCrop(start, 100, { x: 0.5, y: 0.75 }, { x: 0.25, y: 0.25 }, false)
  const design = { ...initialCrop, ...drag }
  assert.deepEqual(sourceRect(image, print, design), [300, 200, 300, 400])
  const pan = dragCrop(
    cropBox(image, print, design),
    design.zoom,
    { x: 0.375, y: 0.5 },
    { x: 1, y: -1 },
    true,
  )
  assert.deepEqual(sourceRect(image, print, { ...design, ...pan }), [900, 0, 300, 400])
})

test("the top left of a rotated crop samples the corresponding original corner", () => {
  const image = { width: 1200, height: 800 }
  const corners = [
    [0, 0],
    [0, 400],
    [800, 400],
    [800, 0],
  ]
  for (const [turn, [x, y]] of corners.entries()) {
    const photo = { turn, zoom: 200, panX: 100, panY: 100 }
    assert.deepEqual(sourceRect(image, [1, 1], photo).map(Math.round), [x, y, 400, 400])
  }
})

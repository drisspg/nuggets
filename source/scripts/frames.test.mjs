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

test("floating artwork stays centered and independent of glass size", () => {
  const d = { ...design, mount: 2, basis: 3, width: 20, height: 16, artWidth: 14.5, artHeight: 11 }
  const g = layout(d)
  assert.equal(g.error, "")
  assert.deepEqual(g.glass, [20, 16])
  assert.deepEqual(g.art, [14.5, 11])
  assert.deepEqual(g.borders, [2.4375, 2.1875])
  assert.deepEqual(g.boardInsets, [2.75, 2.5])
  assert.deepEqual(layout({ ...d, width: 22 }).art, g.art)
  assert.deepEqual(layout({ ...d, artHeight: 12 }).outer, g.outer)
  assert.match(layout({ ...d, artWidth: 19.375 }).error, /artwork/i)
  assert.match(layout({ ...d, height: 11.5 }).error, /artwork/i)
})

test("independent mat windows follow the print and the per-side overlap", () => {
  const d = { ...design, basis: 3, width: 20, height: 16, artWidth: 14.5, artHeight: 11 }
  const g = layout(d)
  assert.equal(g.error, "")
  assert.deepEqual(g.window, [14.25, 10.75])
  assert.deepEqual(g.borders, [2.5625, 2.3125])
  assert.deepEqual(g.boardInsets, [2.875, 2.625])
  const wider = layout({ ...d, overlap: 0.25 })
  assert.deepEqual(wider.window, [14, 10.5])
  assert.deepEqual(wider.art, g.art)
  assert.deepEqual(wider.outer, g.outer)
  assert.match(layout({ ...d, overlap: 5.5 }).error, /overlap/i)
  assert.match(layout({ ...d, artWidth: 20 }).error, /window/i)
  assert.match(layout({ ...d, artWidth: 20.25, overlap: 1 }).error, /glass/i)
})

test("without a mat the frame can cover the print on one axis and show backing on the other", () => {
  const d = { ...design, mount: 1, basis: 3, artWidth: 16, artHeight: 18 }
  const g = layout(d)
  assert.equal(g.error, "")
  assert.deepEqual(g.borders, [-0.3125, 0.6875])
  assert.deepEqual(g.boardInsets, [0, 1])
  assert.match(layout({ ...d, artWidth: 16.125 }).error, /glass/i)
})

test("metric glass and print round-off does not create a negative inset", () => {
  const mm = (n) => +(n / 25.4).toFixed(6)
  const d = {
    ...design,
    mount: 1,
    face: mm(20),
    rabbet: mm(10),
    gap: mm(1),
    width: mm(322),
    height: mm(422),
    basis: 2,
  }
  const [width, height] = layout(d).glass
  const exact = { ...d, basis: 3, width, height, artWidth: mm(300), artHeight: mm(400) }
  const g = layout(exact)
  assert.equal(g.error, "")
  assert.deepEqual(g.boardInsets, [0, 0])
  const flush = layout({ ...exact, width: mm(318), height: mm(418) })
  assert.deepEqual(flush.borders, [0, 0])
  const boundary = layout({ ...exact, width: 16, artWidth: 16.000005 })
  assert.equal(boundary.error, "")
  assert.equal(boundary.boardInsets[0], 0)
  assert.match(layout({ ...exact, artWidth: mm(300.01) }).error, /glass/i)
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

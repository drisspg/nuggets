// Like glass sizing, but with separate artwork dimensions.
export const independent = 3

// Inputs round to 0.5 microinch either way. The longest clearance expression
// (outside length minus two runs) combines up to nine such errors.
export const tolerance = 5e-6

// All lengths in inches. Clearance is per edge; border is measured from the sight opening.
export function layout(d) {
  const lip = d.rabbet - d.gap
  const margin = d.mount === 1 ? -lip : d.border - (d.mount === 0 ? d.overlap : 0)
  const sight = [d.width, d.height].map((n) => n - 2 * [lip, -margin, d.face, lip][d.basis])
  const offset = (n) => sight.map((x) => x + 2 * n)
  const glass = offset(lip),
    art = d.basis === independent ? [d.artWidth, d.artHeight] : offset(-margin),
    outer = offset(d.face),
    window = art.map((n) => n - 2 * d.overlap)
  const inset = d.mount === 0 ? window : art
  const difference = (a, b) => (Math.abs(a - b) <= tolerance + 1e-12 ? 0 : a - b)
  const borders = sight.map((n, i) => difference(n, inset[i]) / 2)
  const boardInsets = glass.map((n, i) => difference(n, inset[i]) / 2)
  const stack = d.glass + d.paper + d.back + (d.mount === 1 ? 0 : d.board) + d.spacer
  // A key spanning a 45° miter reaches half its edge run along each axis.
  const spacing = d.depth / (d.splines + 1)
  const reachesRabbet = spacing - d.kerf / 2 <= d.recess + tolerance
  const limit = reachesRabbet ? d.face - d.rabbet : d.face
  const checks = [
    [d.rabbet >= d.face, "Rabbet width must be less than face width."],
    [lip <= 0, "Clearance must be smaller than rabbet width."],
    [d.recess >= d.depth, "Rabbet depth must leave wood at the front."],
    [Math.min(...sight, ...art) <= 0, "Increase the size or reduce the borders."],
    [
      !d.mount && Math.min(...window) <= tolerance,
      "The mat window needs to be larger than zero. Reduce print overlap or enlarge the artwork.",
    ],
    [
      art.some((n, i) => difference(n, glass[i]) > 0),
      d.basis === independent
        ? "Artwork extends beyond the glass. Enlarge the glass or reduce the artwork size."
        : "Print extends beyond the glass. Reduce overlap.",
    ],
    [
      !d.mount && Math.min(...borders) <= tolerance,
      "The mat window must fit inside the frame opening. Enlarge the glass or increase print overlap.",
    ],
    [
      d.mount === 2 && Math.min(...borders) <= tolerance,
      "Floating artwork needs a visible border on all sides. Enlarge the glass or reduce the artwork size.",
    ],
    [stack > d.recess + 1e-8, "Stack exceeds rabbet depth. Deepen the rabbet or thin the stack."],
    [d.mount === 2 && !d.spacer, "Add a spacer for floating artwork."],
    [
      d.splines && spacing - d.kerf <= tolerance,
      "Reduce the spline thickness to leave wood between slots.",
    ],
    [
      d.splines && 2 * limit - d.run <= tolerance,
      reachesRabbet
        ? "Shorten the spline run to avoid cutting into the rabbet."
        : "Shorten the spline run to stay inside the frame face.",
    ],
    [
      d.splines && Math.min(...outer) - 2 * d.run <= tolerance,
      "Shorten the spline run so opposite keys do not meet.",
    ],
  ]
  const error = checks.find(([failed]) => failed)?.[1] ?? ""
  return { glass, art, outer, sight, window, borders, boardInsets, stack, error }
}

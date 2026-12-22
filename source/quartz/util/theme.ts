export interface ColorScheme {
  light: string
  lightgray: string
  gray: string
  darkgray: string
  dark: string
  secondary: string
  tertiary: string
  highlight: string
  textHighlight: string
}

interface Colors {
  lightMode: ColorScheme
  darkMode: ColorScheme
}

export interface Theme {
  typography: {
    header: string
    body: string
    code: string
  }
  cdnCaching: boolean
  colors: Colors
  fontOrigin: "googleFonts" | "local"
}

export type ThemeKey = keyof Colors

// Use as a typography value to render with the reader's own UI font and download nothing.
export const SYSTEM_FONT = "system"

const DEFAULT_SANS_SERIF =
  '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
const DEFAULT_MONO = "ui-monospace, SFMono-Regular, SF Mono, Menlo, monospace"

function fontStack(font: string, fallback: string) {
  return font === SYSTEM_FONT ? fallback : `"${font}", ${fallback}`
}

export function googleFontHref(theme: Theme) {
  const { code, header, body } = theme.typography
  const families = [
    [code, "wght@400;700"],
    [header, "wght@400;700"],
    [body, "ital,wght@0,400;0,600;1,400;1,600"],
  ]
    .filter(([font]) => font !== SYSTEM_FONT)
    .map(([font, axes]) => `family=${font.replaceAll(" ", "+")}:${axes}`)
  return `https://fonts.googleapis.com/css2?${families.join("&")}&display=swap`
}

export function joinStyles(theme: Theme, ...stylesheet: string[]) {
  return `
${stylesheet.join("\n\n")}

:root {
  --light: ${theme.colors.lightMode.light};
  --lightgray: ${theme.colors.lightMode.lightgray};
  --gray: ${theme.colors.lightMode.gray};
  --darkgray: ${theme.colors.lightMode.darkgray};
  --dark: ${theme.colors.lightMode.dark};
  --secondary: ${theme.colors.lightMode.secondary};
  --tertiary: ${theme.colors.lightMode.tertiary};
  --highlight: ${theme.colors.lightMode.highlight};
  --textHighlight: ${theme.colors.lightMode.textHighlight};

  --headerFont: ${fontStack(theme.typography.header, DEFAULT_SANS_SERIF)};
  --bodyFont: ${fontStack(theme.typography.body, DEFAULT_SANS_SERIF)};
  --codeFont: ${fontStack(theme.typography.code, DEFAULT_MONO)};
}

:root[saved-theme="dark"] {
  --light: ${theme.colors.darkMode.light};
  --lightgray: ${theme.colors.darkMode.lightgray};
  --gray: ${theme.colors.darkMode.gray};
  --darkgray: ${theme.colors.darkMode.darkgray};
  --dark: ${theme.colors.darkMode.dark};
  --secondary: ${theme.colors.darkMode.secondary};
  --tertiary: ${theme.colors.darkMode.tertiary};
  --highlight: ${theme.colors.darkMode.highlight};
  --textHighlight: ${theme.colors.darkMode.textHighlight};
}
`
}

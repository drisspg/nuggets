const themeStorageKey = "nuggets-theme"
const currentTheme = localStorage.getItem(themeStorageKey) ?? "dark"
document.documentElement.setAttribute("saved-theme", currentTheme)

const emitThemeChangeEvent = (theme: "light" | "dark") => {
  const event: CustomEventMap["themechange"] = new CustomEvent("themechange", {
    detail: { theme },
  })
  document.dispatchEvent(event)
}

// Miter and other same-origin documents share the blog’s theme preference.
window.addEventListener("storage", ({ key, newValue }) => {
  if (key !== themeStorageKey || (newValue !== "dark" && newValue !== "light")) return
  document.documentElement.setAttribute("saved-theme", newValue)
  emitThemeChangeEvent(newValue)
})

document.addEventListener("nav", () => {
  const switchTheme = (_e: Event) => {
    const newTheme =
      document.documentElement.getAttribute("saved-theme") === "dark" ? "light" : "dark"
    document.documentElement.setAttribute("saved-theme", newTheme)
    localStorage.setItem(themeStorageKey, newTheme)
    emitThemeChangeEvent(newTheme)
  }

  const themeButton = document.querySelector("#darkmode") as HTMLButtonElement
  themeButton.addEventListener("click", switchTheme)
  window.addCleanup(() => themeButton.removeEventListener("click", switchTheme))
})

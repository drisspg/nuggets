import { QuartzConfig } from "./quartz/cfg"
import * as Plugin from "./quartz/plugins"

/**
 * Quartz 4.0 Configuration
 *
 * See https://quartz.jzhao.xyz/configuration for more information.
 */
const config: QuartzConfig = {
  configuration: {
    pageTitle: "Nuggets",
    pageTitleSuffix: "",
    enableSPA: true,
    enablePopovers: false,
    analytics: {
      provider: "goatcounter",
      websiteId: "drisspg",
    },
    locale: "en-US",
    baseUrl: "drisspg.github.io/nuggets",
    ignorePatterns: ["private", "templates", ".obsidian"],
    defaultDateType: "created",
    theme: {
      fontOrigin: "googleFonts",
      cdnCaching: true,
      typography: {
        header: "system",
        body: "system",
        code: "JetBrains Mono",
      },
      colors: {
        lightMode: {
          light: "#ffffff",
          lightgray: "#dedede",
          gray: "#636363",
          darkgray: "#222222",
          dark: "#141414",
          secondary: "#8a5a14",
          tertiary: "#5c5c5c",
          highlight: "rgba(201, 138, 43, 0.12)",
          textHighlight: "rgba(201, 138, 43, 0.28)",
        },
        darkMode: {
          light: "#000000",
          lightgray: "#2a2a2a",
          gray: "#a3a3a3",
          darkgray: "#dcdcdc",
          dark: "#f5f5f5",
          secondary: "#e0a94f",
          tertiary: "#b0b0b0",
          highlight: "rgba(224, 169, 79, 0.14)",
          textHighlight: "rgba(224, 169, 79, 0.28)",
        },
      },
    },
  },
  plugins: {
    transformers: [
      Plugin.FrontMatter(),
      Plugin.SocialImage(),
      Plugin.CreatedModifiedDate({
        priority: ["frontmatter", "filesystem"],
      }),
      Plugin.DocEmbeds(),
      Plugin.NativeCharts(),
      Plugin.SyntaxHighlighting({
        theme: {
          light: "github-light-default",
          dark: "github-dark",
        },
        keepBackground: false,
      }),
      Plugin.CodeAnnotations(),
      Plugin.NotebookCells(),
      Plugin.ObsidianFlavoredMarkdown({ enableInHtmlEmbed: true }),
      Plugin.GitHubFlavoredMarkdown(),
      Plugin.TableOfContents({ collapseByDefault: true }),
      Plugin.CrawlLinks({ markdownLinkResolution: "shortest" }),
      Plugin.Description(),
      Plugin.Latex({ renderEngine: "katex" }),
    ],
    filters: [Plugin.RemoveDrafts()],
    emitters: [
      Plugin.AliasRedirects(),
      Plugin.ComponentResources(),
      Plugin.ContentPage(),
      Plugin.FolderPage(),
      Plugin.TagPage(),
      Plugin.ContentIndex({
        enableSiteMap: true,
        enableRSS: true,
      }),
      Plugin.Assets(),
      Plugin.Static(),
      Plugin.Static({ source: "raw_html", destination: "" }),
      Plugin.NotFoundPage(),
    ],
  },
}

export default config

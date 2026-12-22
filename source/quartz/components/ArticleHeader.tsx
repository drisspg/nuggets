import { FilePath, joinSegments, pathToRoot, slugifyFilePath } from "../util/path"
import { classNames } from "../util/lang"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"

function asString(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined
}

const ArticleHeader: QuartzComponent = ({ fileData, displayClass }: QuartzComponentProps) => {
  if (fileData.slug === "index") return null

  const title = asString(fileData.frontmatter?.title) ?? "Untitled"
  const dek = asString(fileData.frontmatter?.dek) ?? asString(fileData.frontmatter?.description)
  const hero = asString(fileData.frontmatter?.hero)
  const baseDir = pathToRoot(fileData.slug!)

  return (
    <header class={classNames(displayClass, "article-hero")}>
      <h1>{title}</h1>
      {dek && <p class="article-dek">{dek}</p>}
      {hero && (
        <figure class="article-hero-media">
          <img
            src={joinSegments(baseDir, slugifyFilePath(hero as FilePath))}
            alt={asString(fileData.frontmatter?.heroAlt) ?? ""}
          />
        </figure>
      )}
    </header>
  )
}

ArticleHeader.css = `
.article-hero {
  display: block;
  margin: 2.5rem 0 1.5rem;
}

.article-hero h1 {
  color: var(--heading-color, var(--dark));
  font-family: var(--headerFont);
  font-size: clamp(2.1rem, 5vw, 2.9rem);
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.08;
  margin: 0;
}

.article-dek {
  color: var(--gray);
  font-size: 1.2rem;
  line-height: 1.6;
  margin: 0.75rem 0 0;
  max-width: 42rem;
}


.article-hero-media {
  margin: 1.6rem 0 0;
}

.article-hero-media img {
  aspect-ratio: 16 / 9;
  object-fit: cover;
  width: 100%;
}

`

export default (() => ArticleHeader) satisfies QuartzComponentConstructor

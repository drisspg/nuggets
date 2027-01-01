import { FilePath, QUARTZ, joinSegments } from "../../util/path"
import { QuartzEmitterPlugin } from "../types"
import fs from "fs"
import { glob } from "../../util/glob"
import DepGraph from "../../depgraph"

interface StaticDirectory {
  source: string
  destination: string
}

const defaults = { source: joinSegments(QUARTZ, "static"), destination: "static" }

export const Static: QuartzEmitterPlugin<StaticDirectory> = ({
  source,
  destination,
} = defaults) => ({
  name: source === defaults.source ? "Static" : `Static:${source}`,
  getQuartzComponents() {
    return []
  },
  async getDependencyGraph({ argv, cfg }, _content, _resources) {
    const graph = new DepGraph<FilePath>()
    const fps = await glob("**", source, cfg.configuration.ignorePatterns)
    for (const fp of fps) {
      graph.addEdge(
        joinSegments(source, fp) as FilePath,
        joinSegments(argv.output, destination, fp) as FilePath,
      )
    }

    return graph
  },
  async emit({ argv, cfg }, _content, _resources): Promise<FilePath[]> {
    const fps = await glob("**", source, cfg.configuration.ignorePatterns)
    await fs.promises.cp(source, joinSegments(argv.output, destination), {
      recursive: true,
      dereference: true,
    })
    return fps.map((fp) => joinSegments(argv.output, destination, fp)) as FilePath[]
  },
})

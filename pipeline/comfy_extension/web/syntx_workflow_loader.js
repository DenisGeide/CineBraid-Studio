import { app } from "../../scripts/app.js";

const PARAMETER = "syntx_workflow";
const IMAGE_PARAMETER = "syntx_image";
const FOLDER_PARAMETER = "syntx_folder";

function fitLoadedWorkflow() {
  const fitCanvas = () => {
    if (typeof app.canvas?.fitViewToSelectionAnimated === "function") {
      app.canvas.fitViewToSelectionAnimated();
      return;
    }

    const fitIcon = document.querySelector("i.icon-\\[lucide--focus\\]");
    fitIcon?.closest("button")?.click();
  };

  requestAnimationFrame(() => requestAnimationFrame(fitCanvas));
}

app.registerExtension({
  name: "Syntx.WorkflowUrlLoader",
  async setup() {
    const url = new URL(window.location.href);
    const workflowPath = url.searchParams.get(PARAMETER);
    const imageName = url.searchParams.get(IMAGE_PARAMETER);
    const folderName = url.searchParams.get(FOLDER_PARAMETER);
    if (!workflowPath) return;

    url.searchParams.delete(PARAMETER);
    url.searchParams.delete(IMAGE_PARAMETER);
    url.searchParams.delete(FOLDER_PARAMETER);
    window.history.replaceState({}, "", url);

    const normalized = workflowPath.replaceAll("\\", "/");
    if (!normalized.startsWith("workflows/") || normalized.includes("..")) {
      console.error(`[Syntx] Refusing unsafe workflow path: ${workflowPath}`);
      return;
    }

    try {
      const response = await fetch(`/userdata/${encodeURIComponent(normalized)}`, {
        cache: "no-store",
      });
      if (!response.ok) {
        throw new Error(`workflow fetch failed with HTTP ${response.status}`);
      }
      const workflow = await response.json();
      if (
        imageName?.startsWith("pasted/SYNTX_") &&
        !imageName.includes("..")
      ) {
        for (const node of workflow.nodes ?? []) {
          if (node.type !== "LoadImage") continue;
          const values = Array.isArray(node.widgets_values)
            ? node.widgets_values
            : [];
          node.widgets_values = [imageName, ...values.slice(1)];
        }
      }
      if (
        folderName?.startsWith("pasted/SYNTX_") &&
        !folderName.includes("..")
      ) {
        for (const node of workflow.nodes ?? []) {
          if (node.type !== "LoadImageDataSetFromFolder") continue;
          const values = Array.isArray(node.widgets_values)
            ? node.widgets_values
            : [];
          node.widgets_values = [folderName, ...values.slice(1)];
        }
      }
      const displayName = normalized.split("/").at(-1)?.replace(/\.json$/i, "");
      await app.loadGraphData(workflow, true, true, displayName, {
        openSource: "syntx_url",
      });
      fitLoadedWorkflow();
      console.info(`[Syntx] Displaying workflow: ${normalized}`);
    } catch (error) {
      console.error(`[Syntx] Failed to display workflow ${normalized}`, error);
    }
  },
});

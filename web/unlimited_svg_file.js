const { app } = window.comfyAPI.app;

app.registerExtension({
    name: "UnlimitedSVG.FileInput",
    loadedGraphNode(node) {
        if (node.type !== "PrimitiveStringMultiline" || !node.properties?.unlimited_svg_file_input) return;
        const source = node.widgets?.find(widget => widget.name === "value");
        if (!source || node.widgets.some(widget => widget.name === "Open SVG file")) return;

        const button = node.addWidget("button", "Open SVG file", null, () => {
            const picker = document.createElement("input");
            picker.type = "file";
            picker.accept = ".svg,image/svg+xml";
            picker.onchange = async () => {
                const file = picker.files?.[0];
                if (!file) return;
                try {
                    const markup = await file.text();
                    const root = new DOMParser().parseFromString(markup, "application/xml").documentElement;
                    if (root.localName !== "svg") throw new Error("Choose a valid SVG document.");
                    source.value = markup;
                    source.callback?.(markup);
                    node.graph?.change();
                    node.setDirtyCanvas(true, true);
                } catch (error) {
                    app.extensionManager.toast.add({ severity: "error", summary: "Could not open SVG", detail: error.message });
                }
            };
            picker.click();
        });
        button.serialize = false;
    },
});

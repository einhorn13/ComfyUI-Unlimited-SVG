"""ComfyUI V3 extension entrypoint for ComfyUI-Unlimited-SVG."""

from comfy_api.latest import ComfyExtension

from .unlimited_svg.nodes import (
    UnlimitedSVGEncodeImage,
    UnlimitedSVGGenerate,
    UnlimitedSVGLoader,
    UnlimitedSVGPostProcess,
    UnlimitedSVGRasterize,
    UnlimitedSVGRegionTrace,
)


# Frontend extension: live SVG preview inside "Image to SVG" while it generates.
WEB_DIRECTORY = "./web"


class UnlimitedSVGExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            UnlimitedSVGLoader,
            UnlimitedSVGEncodeImage,
            UnlimitedSVGGenerate,
            UnlimitedSVGPostProcess,
            UnlimitedSVGRasterize,
            UnlimitedSVGRegionTrace,
        ]


async def comfy_entrypoint():
    return UnlimitedSVGExtension()

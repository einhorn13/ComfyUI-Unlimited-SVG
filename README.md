# ComfyUI-Unlimited-SVG

Turn a raster image into editable SVG paths with Baidu Unlimited-SVG. This fork of [NidAll’s node pack](https://github.com/NidAll/ComfyUI-Unlimited-SVG) adds an INT8 DP4A kernel.

With INT8 quantization and our optimized ComfyUI implementation, we measured a **10.3× speedup** .

| Original JPEG | SVG drawing sequence |
| --- | --- |
| <img src="assets/papercraft-koi.jpg" width="440" alt="Girl flying a paper carp kite above golden terraced fields"> | <img src="assets/papercraft-koi.gif" width="440" alt="Animation showing the SVG landscape, girl and kite appearing in drawing order"> |

[Download the example workflow](workflows/image_to_svg.json) · [Source JPEG](assets/papercraft-koi.jpg) · [Editable SVG](assets/papercraft-koi.svg)

## Install

1. Download this repository and place its contents in `ComfyUI/custom_nodes/ComfyUI-Unlimited-SVG/`. The six node IDs are shared with the NidAll pack. Enable one copy at a time.
2. Install `requirements.txt` with the Python interpreter that runs ComfyUI. For Windows portable, run the following from the portable installation directory:

   ```powershell
   .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-Unlimited-SVG\requirements.txt
   ```

3. Download [unlimited-svg-int8.safetensors](https://huggingface.co/Einhorn/unlimited-svg-int8/blob/main/unlimited-svg-int8.safetensors) and place it in `ComfyUI/models/unlimited_svg/` and restart ComfyUI. 

## Model

All generation workflows use [**unlimited-svg-int8**](https://huggingface.co/Einhorn/unlimited-svg-int8/blob/main/unlimited-svg-int8.safetensors), our single-file INT8 ConvRot quantization of [Baidu Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG). It includes the tokenizer, a quantized output head and padded ConvRot-256 expert projections.

## Workflows

Drag a workflow JSON onto the ComfyUI canvas. For image inputs, upload your raster in **Load Image**.

| Workflow | What it does |
| --- | --- |
| [Basic image to SVG](workflows/image_to_svg.json) | Vectorize an image at the native 2048 encoder resolution and temperature 0, then inspect decoding speed. |
| [Technical drawing](workflows/img_to_svg_clean_and_qa.json) | Trace a diagram at temperature 0, clean its coordinates and compare the render with the input. |
| [Clean and split an SVG](workflows/svg_split_layers.json) | Click **Open SVG file** in **SVG source** or paste markup, then run to save geometry and text as separate SVGs and preview the alpha mask. This workflow needs no model. |

## CUDA allocator warnings

If your console repeatedly prints `Attempting uncaptured free of a captured allocation`, add `--disable-cuda-malloc` to your usual ComfyUI launch command and restart. If the command already includes `--cuda-malloc`, replace it with `--disable-cuda-malloc`. This selects PyTorch's native allocator for the whole ComfyUI process. CUDA graphs remain available.

For a standard installation:

```bash
python main.py --disable-cuda-malloc
```

## Credits

Built on [NidAll’s native ComfyUI implementation](https://github.com/NidAll/ComfyUI-Unlimited-SVG/tree/13ba5e52b2fc2dff2ac1ff94b66ae64bc04c4f7f) and [Baidu’s Unlimited-SVG model](https://github.com/baidu/Unlimited-SVG). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for the code license and upstream attributions.

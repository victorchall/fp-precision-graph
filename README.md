# Precision visualizer

This is a basic application that allows you to visualize the precision of a floating point number with various mantissa and exponent sizes along the real number line.

It is based off Olli Etuaho's [js app](http://oletus.github.io/float16-simulator.js/) ([code](https://github.com/Oletus/float16-simulator.js)) that has functions to simulate floating point operations at arbitrary precision, but converted to Python and using matplotlib for visualization along with common precisions implemented in Nvidia GPU or other hardware.

The purpose is to visual precision and dynamic range, allowing zoom across the real number line.

All graphs are of the real number line (x) against the quantized dtype (y).  This is only a quick approximation for visualization purposes, and actual behavior for casting inputs, calculations, and rounding of accumulations will depend on the specific hardware op or software stack being used.

## Requirements

- Python 3 (written in 3.10)
- tkinter
- matplotlib
- numpy

## Usage

Launch app with 

`python precision.py`

Try out the zoom and recenter buttons to compare how different numbers are represented. For instance, try zooming in on the number 1.0 (1e0) and see how the precisions compare as you zoom in, or zoom to ~1e5 to see where FP16 range is limited (65,504).  Toggle different dtypes to compare them with less clutter.

### FP8

The simulation for FP8 is only trivially implemented and probably needs more investigation of the [FP8 paper](https://arxiv.org/abs/2209.05433) and the actual hardware implementation and behavior. 

### Further reading

Low bit formats, particularly 9-bit and 4-bit variants, are often used within microscaling formats for weight quantization whether post-training quanization or pre-training model design. For information on how low-bit data types are used in practice by micro-scaling, check out these resources on microscaling formats:

[Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537)

[Reverse Engineering GGUF (video)](https://www.youtube.com/watch?v=vW30o4U9BFE) (discussing ggml's [llama.cpp](https://github.com/ggml-org/llama.cpp))

[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149v1)

[What's MXFP4?](https://huggingface.co/blog/RakshitAralimatti/learn-ai-with-me) (used by [gpt oss](https://huggingface.co/openai/gpt-oss-20b))

[SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models](https://arxiv.org/abs/2411.05007) and [github](https://github.com/nunchaku-tech/nunchaku)

[Recipes for Pre-training LLMs with MXFP8](https://arxiv.org/abs/2506.08027)

[8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861) (basis of [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) which includes optimizer state quantization such as AdamW8bit)


![screenshot](preview01.png)
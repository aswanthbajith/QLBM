"""Render the saved 48-by-24 D2Q9 dam-break fields as a flat 2D GIF."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (name, FONT_DIR / name):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("dam_break_long/liquid_fraction.npz"))
    parser.add_argument("--output", type=Path, default=Path("dam_break_2D_vertical_cross_section.gif"))
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        steps, liquid = data["step"], data["liquid_fraction"]
    if (steps.ndim != 1 or len(steps) < 2 or not np.isfinite(steps).all()
        or not np.all(np.diff(steps) > 0) or not np.all(steps == np.floor(steps))
        or liquid.shape != (len(steps), 24, 48) or not np.isfinite(liquid).all()
        or liquid.min() < 0 or liquid.max() > 1):
        parser.error("expected increasing steps and bounded 24-by-48 phase frames")
    low, high = np.array([246, 250, 254]), np.array([9, 62, 120])
    def color(v):
        return np.rint(low + np.asarray(v)[..., None] * (high - low)).astype('uint8')

    x0, y0, cell = 120, 139, 12
    w, h = 48 * cell, 24 * cell
    frames = []
    for step, field in zip(steps, liquid):
        frame = Image.new("RGB", (880, 560), "white")
        d = ImageDraw.Draw(frame)
        d.text((40, 31), "2D vertical cross-section", font=font(34, bold=True), fill="#10243a")
        d.text((41, 79), f"Dam-break simulation  |  Time step {step} / {steps[-1]}",
               font=font(20), fill="#3c526a")
        block = Image.fromarray(color(field[::-1])).resize((w, h), Image.Resampling.NEAREST)
        frame.paste(block, (x0, y0))
        d.rectangle((x0-1, y0-1, x0+w, y0+h), outline="#162c46", width=2)
        for x in range(0, 49, 12):
            t = x0 + x * cell
            d.line((t, y0+h, t, y0+h+6), fill="#162c46", width=2)
            d.text((t, y0+h+11), str(x), font=font(15), fill="#162c46", anchor="mt")
        for y in range(0, 25, 6):
            t = y0+h-y*cell
            d.line((x0-6, t, x0, t), fill="#162c46", width=2)
            d.text((x0-11, t), str(y), font=font(15), fill="#162c46", anchor="rm")
        d.text((x0+w/2, y0+h+42), "Length x (lattice cells)", font=font(19),
               fill="#10243a", anchor="mt")
        label = Image.new("RGBA", (230, 29))
        ImageDraw.Draw(label).text((115,14), "Height y (lattice cells)", font=font(18),
                                   fill="#10243a", anchor="mm")
        label = label.rotate(90, expand=True)
        frame.paste(label,(34,int(y0+h/2-label.height/2)),label)
        d.text((726, 141), "Liquid fraction", font=font(17, bold=True), fill="#10243a")
        bar_h, bar_y, bx = 235, 174, 748
        bar = np.broadcast_to(color(np.linspace(1,0,bar_h))[:,None,:], (bar_h,22,3)).copy()
        frame.paste(Image.fromarray(bar),(bx,bar_y))
        d.rectangle((bx-1,bar_y-1,bx+22,bar_y+bar_h), outline="#162c46")
        for v in (1.0,0.5,0.0):
            pos = bar_y + round((1-v)*(bar_h-1))
            d.text((bx+32,pos),f"{v:.1f}",font=font(15),fill="#162c46",anchor="lm")
        d.line((40,510,840,510),fill="#d1dce8")
        d.text((40,525), "Only length and height are simulated. Out-of-plane width is not modeled.",
               font=font(16), fill="#3c526a")
        frames.append(frame.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out,save_all=True,append_images=frames[1:],loop=0,duration=110,
                   disposal=2,optimize=True)
    with Image.open(out) as check:
        if check.n_frames != len(steps):
            raise RuntimeError("GIF frame count differs from source snapshot count")
    print(f"Saved {len(steps)} original frames: {out}")


if __name__ == "__main__":
    main()

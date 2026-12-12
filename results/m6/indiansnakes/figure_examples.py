"""Figure: indiansnakes.org photos through the frozen M5 app pipeline: 8 right answers and 2 mistakes."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
TILE, PAD, TEXT_H, COLS = 340, 10, 92, 5
PICKS = [  # (photo, common name, page)
    ("1649495336147.jpg", "Spectacled cobra", "spectacled cobra"),
    ("1656780996687.jpg", "Russell's viper", "russell's viper"),
    ("1649427307575.jpg", "Common krait", "common krait"),
    ("1649488114472.jpg", "Saw-scaled viper", "sochurek’s saw-scaled viper"),
    ("1656610857770.jpg", "King cobra", "king cobra"),
    ("1649172453240.jpg", "Indian rat snake", "rat snake"),
    ("1649490613021.jpg", "Checkered keelback", "checkered keelback"),
    ("1656782796598.jpg", "Common bronzeback", "common bronzeback tree snake"),
    ("1649495347842.jpg", "Spectacled cobra", "spectacled cobra"),
    ("1649490627667.jpg", "Checkered keelback", "checkered keelback"),
]
VERDICT = {"dangerous": ("Dangerous", (185, 28, 28)), "not_listed": ("Not on WHO list", (45, 106, 79)),
           "unknown": ("Could be dangerous", (185, 28, 28))}
rows = {r["file"]: r for r in csv.DictReader(open(HERE / "site_predictions.csv"))}
font = lambda size, bold=False: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf", size)
canvas = Image.new("RGB", (COLS * (TILE + PAD) + PAD, 2 * (TILE + TEXT_H + PAD) + PAD), "white")
draw = ImageDraw.Draw(canvas)
for i, (f, name, _) in enumerate(PICKS):
    r = rows[f]
    x, y = PAD + (i % COLS) * (TILE + PAD), PAD + (i // COLS) * (TILE + TEXT_H + PAD)
    im = ImageOps.fit(ImageOps.exif_transpose(Image.open(HERE / "photos" / f)).convert("RGB"), (TILE, TILE))
    canvas.paste(im, (x, y))
    right = r["top1"] == r["truth"]
    label, colour = VERDICT[r["verdict"]]
    draw.rectangle([x, y + TILE, x + TILE, y + TILE + TEXT_H], fill=(246, 243, 234))
    draw.text((x + 8, y + TILE + 6), f"{name} ({r['truth']})", fill=(22, 33, 27), font=font(15, True))
    draw.text((x + 8, y + TILE + 30), ("Model: " if right else "Model (wrong): ") + r["top1"], fill=(22, 33, 27) if right else (185, 28, 28), font=font(15))
    draw.rectangle([x + 8, y + TILE + 58, x + 8 + draw.textlength(label, font=font(14, True)) + 12, y + TILE + 82], fill=colour)
    draw.text((x + 14, y + TILE + 61), label, fill="white", font=font(14, True))
canvas.save(HERE / "figure_site_examples.jpg", quality=88)
print(canvas.size)

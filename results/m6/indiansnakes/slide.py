"""One 16:9 slide: the indiansnakes.org test, its numbers, the example figure and the citation."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W, H = 1920, 1080
INK, MUTED, RED, GREEN, PAPER = (22, 33, 27), (85, 97, 90), (185, 28, 28), (45, 106, 79), (246, 243, 234)
F = lambda s, b=False: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if b else "/System/Library/Fonts/Supplemental/Arial.ttf", s)
slide = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(slide)
d.text((70, 50), "Tested on a new source: indiansnakes.org", fill=INK, font=F(54, True))
d.text((70, 122), "Frozen M5 app pipeline · 478 photos of 160 species · no near copy of any training photo", fill=MUTED, font=F(28))
stats = [("57.5%", "top-1 species", INK), ("78.7%", "top-3 species", INK), ("98.2%", "venomous photos called\nDangerous (54 of 55)", RED), ("20 / 20", "Big Four + king cobra\ncalled Dangerous", RED)]
x = 70
for big, small, col in stats:
    d.rounded_rectangle([x, 185, x + 420, 330], radius=16, fill=PAPER)
    d.text((x + 24, 198), big, fill=col, font=F(56, True))
    d.multiline_text((x + 24, 266), small, fill=MUTED, font=F(22), spacing=4)
    x += 450
fig = Image.open(HERE / "figure_site_examples.jpg")
FIG_H = 610
fig = fig.resize((int(fig.width * FIG_H / fig.height), FIG_H))
slide.paste(fig, ((W - fig.width) // 2, 355))
d.text(((W - fig.width) // 2, 355 + fig.height + 12), "First eight: right answers. Last two: mistakes (a lookalike cobra, still Dangerous; a scale close-up called a python).",
       fill=MUTED, font=F(22))
d.text((70, H - 48), "Source: Indian Snakebite Initiative, Indian Snakes, https://www.indiansnakes.org/ (species pages, accessed 28 Nov 2026). Photos © the photographers named on each.",
       fill=MUTED, font=F(20))
slide.save(HERE / "slide_indiansnakes.png")
print(fig.size)

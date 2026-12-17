from pathlib import Path
import requests

OUTPUT = Path.cwd() / "docs" / "demo_samples"
OUTPUT.mkdir(parents=True, exist_ok=True)
IMAGES = [
    ("colorful_lisbon_street.jpg", "https://images.unsplash.com/photo-1757620710313-9ef823b8108b?fm=jpg&q=85&w=1600"),
    ("dramatic_portrait.jpg", "https://images.unsplash.com/photo-1743605691943-dadce3cb4037?fm=jpg&q=85&w=1600"),
    ("mountain_sunrise.jpg", "https://images.unsplash.com/photo-1759434192583-110d20997bfe?fm=jpg&q=85&w=1600"),
    ("neon_city_night.jpg", "https://images.unsplash.com/photo-1740039954808-9bda7ae12084?fm=jpg&q=85&w=1600"),
    ("classic_car_cuba.jpg", "https://images.unsplash.com/photo-1592669707767-ddb9496bf4a2?fm=jpg&q=85&w=1600"),
    ("colorful_fruit_market.jpg", "https://images.unsplash.com/photo-1760705186373-f0fccf98b88c?fm=jpg&q=85&w=1600"),
]
for name, url in IMAGES:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    if not response.headers.get("Content-Type", "").startswith("image/"):
        raise ValueError(f"Not an image response: {name}")
    (OUTPUT / name).write_bytes(response.content)
    print(f"{name}: {len(response.content):,} bytes, {response.headers['Content-Type']}")

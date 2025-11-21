# Geometric Evolution Art

Evolutionary algorithm that recreates images using overlapping geometric shapes. The algorithm evolves populations of semi-transparent circles, rectangles, and triangles to approximate target images through mutation and selection.

## Examples

### Mona Lisa (Leonardo da Vinci)

![Mona Lisa](images/mona_lisa_comparison.png)

### Starry Night (Van Gogh)

![Starry Night](images/starry_night_comparison.png)

### Gumball

![Gumball](images/gumball_comparison.png)

## How It Works

1. Start with random shapes
2. Mutate attributes (position, size, rotation, color, transparency)
3. Keep mutations that reduce pixel difference from target
4. Add new shapes when evolution plateaus

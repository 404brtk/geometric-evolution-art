import random
import copy
import time
import math
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
from datetime import datetime

# configuration settings
target_image_path = "mona_lisa.jpg"
canvas_resolution = (100, 100)

# evolution settings
initial_shape_count = 100 # start with this many shapes
max_shape_count = 100 # max number of shapes
# if you don't wany any new shapes just set it equal to initial_shape_count
add_shape_interval = 500 # generations without improvement before adding a new shape

# mutation settings
mutation_rate = 0.4 # chance for an attribute to change
move_range = 20 # max pixels a shape can move during ONE mutation
render_interval = 25 # refresh the screen every X generations

class GeometricShape:
    def __init__(self, canvas_width, canvas_height, scale_factor=1.0):
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height
        
        # shape type: 0=circle, 1=rectangle, 2=triangle
        self.shape_id = random.choice([0, 1, 2])
        
        # position
        self.x = random.randint(0, canvas_width)
        self.y = random.randint(0, canvas_height)
        
        # size (radius (circles) or half-width (rectangles/triangles))
        base_size = 30 * scale_factor
        self.size = random.randint(2, max(5, int(base_size)))
        
        # rotation angle (in degrees)
        self.angle = random.randint(0, 360)
        
        # color rgba (red, green, blue, alpha)
        self.color = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(30, 150) # min 30 so it's not too faint
            # and max 150 so it's not too solid (shapes should blend together gracefully)
        )

    def mutate(self):
        """Randomly changes attribs of the shape (small random changes accumulating over time)"""

        # modify position
        if random.random() < mutation_rate:
            self.x = max(0, min(self.canvas_width, self.x + random.randint(-move_range, move_range)))
            self.y = max(0, min(self.canvas_height, self.y + random.randint(-move_range, move_range)))

        # size
        if random.random() < mutation_rate:
            self.size = max(1, min(100, self.size + random.randint(-5, 5)))

        # rotation
        if random.random() < mutation_rate:
            self.angle = (self.angle + random.randint(-20, 20)) % 360

        # color (rgb)
        if random.random() < mutation_rate:
            r, g, b, a = self.color
            color_shift = 30
            r = max(0, min(255, r + random.randint(-color_shift, color_shift)))
            g = max(0, min(255, g + random.randint(-color_shift, color_shift)))
            b = max(0, min(255, b + random.randint(-color_shift, color_shift)))
            self.color = (r, g, b, a)
        
        # alpha (transparency)
        if random.random() < mutation_rate:
            r, g, b, a = self.color
            a = max(10, min(200, a + random.randint(-20, 20)))
            self.color = (r, g, b, a)

        # change shape type (low probability - should be rare but possible)
        if random.random() < 0.05:
            self.shape_id = random.choice([0, 1, 2])

    def draw(self, draw_context):
        """Renders the shape."""
        # 0 = circle
        if self.shape_id == 0:
            x0 = self.x - self.size
            y0 = self.y - self.size
            x1 = self.x + self.size
            y1 = self.y + self.size
            draw_context.ellipse([x0, y0, x1, y1], fill=self.color)
            
        # 1 = rectangle (rotated)
        elif self.shape_id == 1:
            self._draw_rotated_rect(draw_context)
            
        # 2 = triangle (rotated)
        elif self.shape_id == 2:
            self._draw_rotated_triangle(draw_context)

    def _draw_rotated_rect(self, draw_context):
        half_size = self.size
        # 4 corner points
        points = [(-half_size, -half_size), (half_size, -half_size), (half_size, half_size), (-half_size, half_size)]
        self._rotate_and_draw(draw_context, points)

    def _draw_rotated_triangle(self, draw_context):
        radius = self.size
        # 3 points: top, bottom right, bottom left
        points = [(0, -radius), (radius, radius), (-radius, radius)]
        self._rotate_and_draw(draw_context, points)

    def _rotate_and_draw(self, draw_context, points):
        radians = math.radians(self.angle)
        cos_val = math.cos(radians)
        sin_val = math.sin(radians)
        
        transformed_points = []
        for px, py in points:
            # apply rotation
            rot_x = px * cos_val - py * sin_val
            rot_y = px * sin_val + py * cos_val
            # apply translation
            transformed_points.append((rot_x + self.x, rot_y + self.y))
            
        draw_context.polygon(transformed_points, fill=self.color)


def render_image(shapes, width, height):
    """Draw all shapes on a blank image."""
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw_context = ImageDraw.Draw(image, "RGBA")
    
    for shape in shapes:
        shape.draw(draw_context)
    return image


def calculate_image_difference(img1, target_array):
    """Calculate sum of absolute differences using numpy (SAD)."""
    arr1 = np.array(img1, dtype=np.int64)
    # substract arrays, take absolute value, sum up all pixel values
    diff = np.sum(np.abs(arr1 - target_array))
    return diff


def save_results_and_plots(target_img, final_img, loss_history):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    # final generated image
    final_name = f"final_result_{timestamp}.png"
    final_img.save(final_name)
    print(f"\nImage saved as: {final_name}")

    # comparison image
    comparison = Image.new("RGB", (target_img.width * 2, target_img.height))
    comparison.paste(target_img, (0, 0))
    comparison.paste(final_img, (target_img.width, 0))
    comparison_name = f"comparison_{timestamp}.png"
    comparison.save(comparison_name)
    print(f"Comparison saved as: {comparison_name}")

    # loss chart
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history, label="Loss Value")
    plt.title("Evolution Progress (Loss over Generations)")
    plt.xlabel("Generations")
    plt.ylabel("Loss (SAD)")
    plt.grid(True)
    plt.legend()
    
    chart_name = f"loss_chart_{timestamp}.png"
    plt.savefig(chart_name)
    print(f"Loss chart saved as: {chart_name}")

    plt.close()


def main():
    print("Starting image evolution...")
    
    # load and prepare target image
    try:
        target_img = Image.open(target_image_path).convert("RGB")
        target_img = target_img.resize(canvas_resolution)
        target_array = np.array(target_img, dtype=np.int64)
        img_width, img_height = target_img.size
        print(f"target loaded: {img_width}x{img_height} px")
    except Exception as e:
        print(f"Error: cannot open {target_image_path}. details: {e}")
        return

    # initialize population
    current_shapes = [GeometricShape(img_width, img_height) for _ in range(initial_shape_count)]
    
    current_img = render_image(current_shapes, img_width, img_height)
    current_loss = calculate_image_difference(current_img, target_array)
    
    # max loss for percentage calculation = pixels*channels*max_diff
    max_possible_loss = img_width * img_height * 3 * 255
    
    # track history for final chart
    loss_history = [current_loss]

    # setup visualization
    plt.ion() # turn on interactive mode
    fig, (ax_original, ax_evolution) = plt.subplots(1, 2, figsize=(10, 5), gridspec_kw={'width_ratios': [1, 1]})
    
    # left plot: original
    ax_original.imshow(target_array.astype('uint8'))
    ax_original.set_title("Original")
    ax_original.axis('off')
    
    # right plot: evolution
    preview_data = ax_evolution.imshow(np.array(current_img))
    ax_evolution.set_title("Initializing...")
    ax_evolution.axis('off')
    
    generation = 0
    last_improvement_gen = 0

    print(f"{'GEN':<8} | {'SHAPES':<7} | {'LOSS':<12} | {'FITNESS':<10} | {'ACTION'}")
    print("-" * 60)

    try:
        while True:
            # clone
            new_shapes = copy.deepcopy(current_shapes)
            
            # mutate
            shape_idx = random.randint(0, len(new_shapes) - 1)
            new_shapes[shape_idx].mutate()
            
            # render and evaluate
            new_img = render_image(new_shapes, img_width, img_height)
            new_loss = calculate_image_difference(new_img, target_array)
            
            # selection
            if new_loss < current_loss:
                current_shapes = new_shapes
                current_loss = new_loss
                current_img = new_img
                last_improvement_gen = generation
            
            loss_history.append(current_loss)
            
            # add new shapes if stuck
            generations_since_improvement = generation - last_improvement_gen
            if generations_since_improvement > add_shape_interval and len(current_shapes) < max_shape_count:
                scale = 1.0 - (len(current_shapes) / max_shape_count)
                new_shape = GeometricShape(img_width, img_height, scale_factor=scale)
                
                current_shapes.append(new_shape)
                
                # recalculate loss for the new list
                current_img = render_image(current_shapes, img_width, img_height)
                current_loss = calculate_image_difference(current_img, target_array)
                
                last_improvement_gen = generation
                print(f"\r{generation:<8} | {len(current_shapes):<7} | {'-':<12} | {'-':<10} | added new layer!")

            # visualization and logging
            if generation % render_interval == 0:
                similarity_percentage = 100 - (current_loss / max_possible_loss * 100)
                
                print(f"\r{generation:<8} | {len(current_shapes):<7} | {current_loss:<12} | {similarity_percentage:.2f}%", end="")
                
                preview_data.set_data(np.array(current_img))
                ax_evolution.set_title(f"gen: {generation}\nshapes: {len(current_shapes)}\nfitness: {similarity_percentage:.2f}%")
                
                plt.pause(0.001)
            
            generation += 1

    except KeyboardInterrupt:
        print("\n\nStopped manually.")
        try:
            plt.close('all')
        except:
            pass
        save_results_and_plots(target_img, current_img, loss_history)

if __name__ == "__main__":
    main()

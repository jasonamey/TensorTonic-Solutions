# Implement Euclidean Distance

Euclidean distance measures the straight-line gap between two points. A nearest-neighbour model uses this gap to decide which observations are close. Each coordinate contributes through the difference between the two points along that axis.

## The displacement gives the distance

Let $x=(1,5)$ and $y=(4,1)$. Travelling from $x$ to $y$ changes the first coordinate by 3 and the second by $-4$. These changes form the perpendicular sides of a right triangle.

$$
d(x,y)=\sqrt{3^2+(-4)^2}=5
$$

Adding the signed changes would give $-1$, even though the points are five units apart. Squaring prevents cancellation. Taking the square root brings the measurement back to the units of the coordinates.

The same reasoning extends beyond two dimensions. The distance is the Euclidean length of the displacement vector $x-y$. Reversing the trip changes the sign of the displacement and preserves its length.

## Feature scale affects closeness

Imagine comparing apartments by floor area and bedroom count. A difference of 20 square metres contributes 400 to the squared distance, while a difference of one bedroom contributes 1. Expressing the area in a different unit could even change which apartment appears closest.

This exercise uses the coordinates as given. In an application, choosing comparable feature scales is part of deciding what closeness should mean.

## Common mistakes to avoid

- **Returning the squared distance** gives 25 for the example above instead of 5.
- **Subtracting the lengths of the points** loses information about their directions. Two different points can lie equally far from the origin.
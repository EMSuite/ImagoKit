# ``ImagoColumns``

Atom columns of a high-resolution image: finding them, fitting a 2D Gaussian to each, and reading the lattice, its strain and
the shifts of a second sublattice from their positions.

The steps and the numbers are those of Atomap 0.4.2 (M. Nord et al., Adv. Struct. Chem. Imaging 3 (2017) 9). Everything is in
pixels, x to the right and y down; the caller applies the image's calibration.

```swift
let search = try ColumnFinder.readSeparation(of: image).suggestion ?? ColumnFinder.Search(separation: 12)
let start = try ColumnFinder.find(in: image, by: search)
let columns = try ColumnRefinement.refined(start, in: image)
let directions = try ColumnPlanes.directions(of: columns)
let reference = try ColumnStrain.Reference(columns, a: directions[0], b: directions[1]) { $0.y > 600 }
let strain = try ColumnStrain.values(columns, a: directions[0], b: directions[1], reference: reference)
```

A weaker sublattice follows from the stronger one: ``ColumnPlanes/positionsBetween(_:along:fraction:)`` gives its first positions
and ``ColumnModel/subtracting(_:from:reach:)`` the image to refine them in. Columns are bright; for a bright-field image with dark
columns take ``ColumnFinder/reciprocal(of:)`` first.

``ColumnScatter`` tells how well the positions repeat. That, and not the error a fit reports, is the uncertainty to give with a position: noise that is
related from pixel to pixel makes the fit's own error several times too small. An error that a whole row of columns shares, as scan jitter, it sees only in part.

A column whose fit was given up has the origin ``AtomColumn/Origin/failedFit``: its position is a centre of mass, or the
one it had where the circle held nothing above its background, and it has no width or volume.

## Topics

### Finding and fitting

- ``ColumnFinder``
- ``ColumnNeighbours``
- ``ColumnRefinement``
- ``ColumnMask``
- ``ColumnModel``
- ``AtomColumn``
- ``ColumnPosition``
- ``ColumnError``

### The lattice

- ``ColumnPlanes``
- ``ColumnDirection``
- ``ColumnStrain``
- ``ColumnScatter``

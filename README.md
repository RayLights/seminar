# Seminar: Data Mining and Data Science Problems (Point Clouds)

Seminar work on data mining with geospatial point clouds (LiDAR).

| Folder or file | Content |
|---|---|
| `charged-ieee/` | The paper: Typst source (`main.typ`), sources (`refs.bib`) and PDF |
| `handin/` | The notebook that was handed in (`WORKING.ipynb`), HTML exports and the quiz |
| `paper2/` | A second version of the notebook |
| `coding/`, `groundfilter/` | Experiments: ground removal with PDAL, Planetary Computer, reading `.laz` files |
| `seminar.md` | Notes |

## Run the notebooks

```bash
conda env create -f coding/environment.yml
```

The LiDAR files (`.las`, `.laz`) are not in the repository. They come from [G-LiHT](https://glihtdata.gsfc.nasa.gov/).

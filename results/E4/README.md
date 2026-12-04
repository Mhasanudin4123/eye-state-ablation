# Color-photograph boxes scored in Appendix B

`color_eye_boxes.csv` is the exact set behind the color-photograph comparison. It contains 1,020 eye-pair boxes from 274 photographs: 888 `OpenEyes` and 132 `ClosedEyes`. The SHA-256 digest of the table is in `color_eye_boxes.csv.sha256`:

```text
a158a55fe56a1846490753bab4711a673113832d847ae062021ffb9489a97a1e
```

The photographs are not in this deposit. Each row names the file and gives the digest of its bytes, so a local copy can be checked against the scored file. One annotation, `NKP_5633.xml`, had no photograph. Seven photographs had no annotation: `NKP_5338.jpg`, `NKP_5339.jpg`, `NKP_5551.jpg`, `NKP_5609.jpg`, `NKP_5721.jpg`, `NKP_5738.jpg`, and `NKP_5741.jpg`. Those files were not scored.

Columns:

- `file`, `split`: photograph name and the folder it came from (`train` or `test`).
- `sha256`, `bytes`, `width`, `height`: digest, size, and pixel size of that photograph.
- `box_id`, `class_name`: box index inside the photograph and the stored label.
- `xmin`, `ymin`, `xmax`, `ymax`: eye-pair box from the Pascal VOC annotation.
- `left_*`, `right_*`: the two square crops that were scored.

The crop rule, with margin 0.3, is the one used at evaluation. For a box of width `w` and height `h`, the side is `max(w/2, h) * 1.3`. The left center is one quarter of the box width from `xmin`, and the right center is three quarters. The vertical center is the midpoint of the box. Each square is the integer crop `(int(cx - side/2), int(cy - side/2), int(cx + side/2), int(cy + side/2))`. Pixels outside the photograph are black. Histogram equalization was not applied. The two crops were averaged at a threshold of 0.5.

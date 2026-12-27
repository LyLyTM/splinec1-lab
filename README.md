# splinec1-lab

Mô hình exact quy mô nhỏ (thư viện chuẩn thuần, số học hữu tỉ
`Fraction`) của **chiều không gian spline cubic C¹** `S¹₃(△)` trên một
phân hoạch tam giác: mỗi tam giác mang một đa thức bậc ≤ 3, liên tục
C¹ qua mọi cạnh trong. Cận dưới Schumaker cho miền đa giác đơn liên:

```
dim S¹₃(△) ≥ LB(△) = 3·V_B + 2·V_I + 1 + σ
```

với `V_B`/`V_I` là số đỉnh biên/trong và `σ` là số đỉnh trong
*singular* (mọi cạnh kề nằm trên đúng hai đường thẳng).
`excess = dim − LB ≥ 0` là lượng mà các phản ví dụ gần đây cho thấy
có thể dương.

Cảm hứng từ abstract arXiv:2612.40071 — *Infinitely Many C¹ Cubic
Spline Spaces Have Their Dimensions Exceed Schumaker's Lower Bounds*
(Ming-Jun Lai, Jayant Parashar, nộp 23/12/2026): phân hoạch 16 tam
giác/11 đỉnh có excess đúng 1 (nhỏ hơn các phản ví dụ Wu–Deng và Potu
trước đó), một họ tham số 18 tam giác/13 đỉnh, cách dựng trên mọi miền
đa giác, và trường hợp excess bằng 2; tác giả kiểm tra bằng Lean 4 và
số học exact. Lab này **chỉ đọc abstract**, không tái lập phân hoạch
hay chứng minh gốc. Cơ chế được hình thức hoá exact ở quy mô nhỏ:
census phân hoạch đa giác lồi và lựa chọn đường chéo lưới, đỉnh
singular/quasi-singular, nhiễu hữu tỉ ngẫu nhiên có seed, bậc
`d = 1..6`, tinh chỉnh Clough–Tocher/Powell–Sabin, ánh xạ nội suy tại
đỉnh và phụ thuộc giữa các ràng buộc.

## Ý tưởng rút gọn ma trận

Đa thức cubic trên một tam giác được tham số hoá bởi 9 dữ liệu jet
(giá trị + gradient tại 3 đỉnh) cộng giá trị tại trọng tâm (toạ độ
"bubble"): 10 dữ liệu cho không gian `P₃` 10 chiều. Qua cạnh trong
`AB`, vết cubic trên `AB` và đạo hàm tiếp tuyến được quyết định bởi
jet tại `A, B` dùng chung; đạo hàm pháp tuyến dọc `AB` là đa thức bậc
hai được quyết định bởi hai đầu mút và giá trị tại trung điểm. Vậy
liên tục C¹ qua `AB` là đúng **một** phương trình tuyến tính: hai đạo
hàm pháp tuyến tại trung điểm bằng nhau. Toàn bộ không gian spline là
nullspace của ma trận hữu tỉ exact kích thước `E_I × (3V + F)`
(`E_I` cạnh trong), và theo Euler, hạng thiếu của ma trận đúng bằng
`σ + excess`.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test, ~13 giây
python3 benchmarks/benchmark.py         # 10 bảng exact, ~45 giây
```

## Phát hiện chính (mô hình tự đặt, exact)

- **Excess bằng 0 ở mọi census nhỏ đã quét**: toàn bộ phân hoạch đa
  giác lồi `n = 3..9` (1/2/5/14/42/132/429 phân hoạch, dim luôn
  `3n + 1`), toàn bộ 512 lựa chọn đường chéo của lưới 3×3, 200 mẫu
  đường chéo lưới 4×4, fan, lưới tam giác, tam giác lồng nhau (cùng
  hướng và ngược hướng), strip zigzag, quasi-singular fan. Điều này
  khớp với việc phản ví dụ nhỏ nhất trong abstract cần tới 16 tam
  giác: excess dương là hiện tượng toàn cục, không xuất hiện ở các
  cấu hình nhỏ/thường.
- **Đỉnh singular là cơ chế hạng thiếu duy nhất ở quy mô này**: lưới
  3×3 có `σ = 0/1/2` ở 392/112/8 lựa chọn đường chéo và dim tương ứng
  45/46/47 — mỗi đỉnh singular cộng đúng 1 chiều, đúng như số hạng
  `σ` của Schumaker. Lưới xen kẽ đường chéo: `σ = 2, 4, 8` cho
  `m = 3, 4, 5`, dim vượt lưới cùng đường chéo đúng `σ`. Phụ thuộc
  giữa các phương trình cạnh (nullspace trái) có chiều đúng `σ` và mỗi
  phụ thuộc cơ sở có support đúng **4** — bốn cạnh quanh đỉnh
  singular, kể cả Powell–Sabin grid2 với `σ = 8` phụ thuộc support 4.
- **Chiều nhảy tại đúng điểm singular, điều kiện hoá suy biến tuyến
  tính**: cross (hình vuông + tâm) có dim 16 khi tâm đúng giữa
  (`σ = 1`) và 15 với mọi độ lệch hữu tỉ `t ≠ 0` đã thử, dù
  `t = ±1/100`. Trị suy biến nhỏ nhất của ma trận ràng buộc (chuẩn hoá
  hàng) tỉ lệ tuyến tính với `|t|`: 0,112455 / 0,020653 / 0,002057 tại
  `t = 1/2, 1/10, 1/100` — quyết định hạng bằng số thực dấu phẩy động
  gần cấu hình singular là không đáng tin, đúng lý do phải dùng số
  học exact.
- **Nhiễu generic xoá mọi singular**: 60 thử lưới 3×3 và 100 thử lưới
  4×4 với đỉnh trong nhiễu hữu tỉ ngẫu nhiên (seed cố định) đều cho
  `σ = 0, excess = 0`. Excess dương trong abstract do đó không phải
  hiện tượng generic mà cần hình học đặc biệt được dựng cẩn thận.
- **Bậc khác tuân công thức**: với `d = 2..6`, dim `S¹_d` khớp công
  thức Strang/Schumaker `C(d+2,2)·F − (2d+1)·E_I + 3·V_I + σ` ở mọi ca
  đã thử (kể cả cross singular, ví dụ `d=2`: 8). Riêng `d = 1` công
  thức vô nghĩa: dim bằng đúng số đỉnh `V` (hàm tuyến tính từng mảnh
  liên tục), vượt công thức tới 6 ở grid2 (9 so với 3).
- **Tinh chỉnh**: Clough–Tocher (chia 3) một tam giác cho dim 12,
  Powell–Sabin (chia 6) cho 21; PS grid2 có `σ = 8`, dim 91; PS grid3
  `σ = 21`, dim 180 — mọi trường hợp excess 0, phần chiều tăng thêm
  đều được `σ` giải thích.
- **Nội suy tại đỉnh luôn khả thi ở các ca này**: ánh xạ giá trị tại
  đỉnh có hạng đúng `V` (toàn ánh) ở mọi ca bảng 8. Không gian con
  jet triệt tiêu tại mọi đỉnh ("bubble-only") có chiều 1 ở đa số ca
  nhưng **0** ở fan 5 và Clough–Tocher grid2 — dấu hiệu chẵn/lẻ toàn
  cục của hệ số bubble qua các cạnh. Kẹp jet biên bằng 0 còn lại
  9 chiều ở grid3, 19 ở CT-grid2.

## Giới hạn

Chỉ đọc abstract của paper cảm hứng; không có toạ độ phân hoạch phản
ví dụ gốc nên lab không kiểm chứng excess dương, chỉ quét vùng mà
excess bằng 0 và cơ chế singular. Census giới hạn ở đa giác lồi
`n ≤ 9` và lưới 3×3 đầy đủ; lưới 4×4 chỉ lấy mẫu có seed. Trị suy
biến ở bảng 5 là số thực chẩn đoán, không dùng cho khẳng định chiều.

## English summary

Exact rational-arithmetic laboratory for the dimension of C¹ cubic
spline spaces `S¹₃` on triangulations versus Schumaker's lower bound
`3V_B + 2V_I + 1 + σ`. Each cubic piece is parametrised by vertex jets
plus a centroid bubble value, so C¹ continuity across an interior edge
is a single exact linear equation (midpoint normal derivatives agree);
the constraint matrix's rank deficiency is exactly `σ + excess`.
Censuses of convex-polygon triangulations (n ≤ 9), all 512 diagonal
choices of the 3×3 grid, fans, lattices, nested triangles and seeded
rational perturbations all have excess 0 — consistent with the
smallest counterexample in the motivating abstract (arXiv:2612.40071,
read at abstract level only) needing 16 triangles. Singular vertices
each add exactly one dimension, with constraint dependencies supported
on their 4 incident edges, and the smallest singular value of the
constraint matrix vanishes linearly as a vertex approaches singularity.

## Giấy phép

MIT — xem `LICENSE`.

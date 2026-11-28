# Việc 1: đọc lại code v6.2 (`f33e781..9e6e4e6`)

Người đọc: Hoàng (cùng trợ lý AI), ngày 21/11/2026. Ghi chú nội bộ, **không đưa vào repo**.

## Kiểm thử
Code gốc `72c43bd` + code nhóm `9e6e4e6` + `patch_t2rag.py`, chạy với LLM giả. Các thư viện nặng (torch, transformers…) được giả lập, vì máy chạy không cài được.
```
----------------------------------------------------------------------
Ran 67 tests in 4.047s

OK
```
Nhánh `hoang/weekend-2111` đã tạo từ `9e6e4e6`. Việc 1 chưa có commit nào, vì chưa sửa code (xem phần "Đề xuất" ở cuối).

## Tóm tắt mức độ

| Mục | Câu hỏi | Kết luận | Mức |
|---|---|---|---|
| 2.1 | Còn trường summary nào chép từ lô đầu? | Không còn **bộ đếm** nào chép sai. Nhưng một số **trường cấu hình** chép từ lô đầu mà **không kiểm tra** các lô có khớp nhau không | nên sửa |
| 2.2a | `_r\d+$` có gộp nhầm 2 cấu hình khác nhau? | **Có**, theo 2 cách đã tái hiện: gộp `dev50` với `dev50_r2` (lượt đọc lại cache, trùng y hệt) và có thể gộp lượt model cũ với model mới | nên sửa (trước khi làm bảng cuối) |
| 2.2b | `--pool_runs "_new\d+$"` gộp đúng không? | T²RAG gốc `new1`/`new2`: **đúng**. T²RAG+ model mới: **không gộp được**, vì hai lượt có tag khác gốc | nên sửa |
| 2.3 | Phá `vi_tone_canonical` | **Đúng**: không tìm ra hai từ khác nhau cho cùng một khoá. Có 2 điểm nhỏ | nhỏ |
| 2.4a | Tắt S5 thì prompt có giống từng ký tự v6.1? | **Đúng** | – |
| 2.4b | Prompt hỏi lại có lộ đáp án vàng? | **Không lộ** | – |
| 2.4c | (phát hiện thêm) | Mẫu nhận diện "từ chối trả lời" bắt nhầm đáp án "Na Uy" | nhỏ |
| 2.5a | Pool 64 luồng có đầy và chặn? | **Có thể**, khi gateway trục trặc và có nhiều lời gọi song song | nên sửa |
| 2.5b | Deadline nên đặt bao nhiêu? | 300 giây khi `thinking=off`, ≥ 420 giây khi để model suy nghĩ | nên sửa (đổi mặc định) |
| 2.6a | Mục 3.4 và 4 chạy độc lập được? | **Được**, chỉ cần đã chạy phần 0. Mục 3.4 cần thêm ô proxy và ô chọn model vì nó gọi model | – |
| 2.6b | Glob mục 4 chỉ lấy file đã gộp? | **Đúng** với file v6. Với file T²RAG gốc (v2), glob thứ hai **có lấy file theo lô**: điều này cố ý và cho kết quả đúng, nhưng lượt 2 của T²RAG gốc có thể không được gộp | nên kiểm tra |

Không có lỗi nào **chặn gộp** (blocks merge).

---

## 2.1 `merge_results.py`

**Kết luận: không còn bộ đếm nào chép từ lô đầu.** Mình đối chiếu từng trường trong summary mà `run_colab.py` sinh ra:
- **cộng hoặc tính lại:** EM, F1, `_repo`, `_lenient`, `by_hops`, recall, `errors`, `seconds`, `avg_*`, `pct_all_resolved`, `total_llm`, `plus_totals` (gồm `s5_*`), `max_completion_tokens`, `n_long_calls`;
- **`trace_dir`:** được ghi vào từng câu.

**Lỗi (nên sửa):** các trường cấu hình dưới đây chép từ lô đầu mà **không kiểm tra** các lô có giống nhau không. Chúng không nằm trong danh sách `SAME`: `openie_md5`, `lang`, `base_method`, `qa_top_k`, `max_qa_steps`, `settings` (`s1_max_steps`, `s2_min_per_clue`, `s4_threshold`).
- **Đầu vào:** gộp hai lô chạy với `--s4_threshold` khác nhau, hoặc một lô chạy sau khi file OpenIE bị HippoRAG ghi đè.
- **Kết quả sai:** gộp im lặng; summary ghi cấu hình của lô đầu.
- **Cách sửa:** thêm các trường trên vào `SAME`. `settings` so như một dict; file cũ không có trường thì bỏ qua. Thêm một test nhỏ vào `test_merge`.

## 2.2 `make_table.py`

Mình dựng bộ file giả có tag đúng như phụ lục của bản bàn giao rồi chạy `make_table.py --pool_runs`.

**a) `_r\d+$` có gộp nhầm không? Có.**
1. **Gộp lượt đọc lại cache:** `trag:dev50` và `trag:dev50_r2` bị gộp thành "TB 2 lượt". `dev50_r2` là bản đọc lại cache, trùng y hệt `dev50`. Trong khi đó lượt 2 thật (`dev50_nocache`) lại đứng riêng một dòng. Kết quả: dòng T²RAG gốc ghi "2 lượt" nhưng thực ra chỉ có một lượt được đếm hai lần, và khoảng tin cậy bị hẹp giả tạo.
2. **Gộp model cũ với model mới:** phụ lục ghi lượt T²RAG+ model mới mang tag `dev50_plus_b_s1_s2_s3_s4_r2`. Nếu thư mục còn lượt `…_r1` của model cũ (từ lượt ablation trước), `_r\d+$` sẽ gộp **model cũ (r1) với model mới (r2)**. Summary không ghi ngày giờ chạy hay phiên bản model, nên code không tự phát hiện được.
- **Cách sửa đề xuất:**
  - Trong `pool_runs`, **từ chối gộp** khi các lượt dùng **cùng một `llm_cache`** (lượt đọc lại cache thì không độc lập), hoặc khác `answer_format`, `embedding`, `llm`, `questions_md5`, `qa_top_k`, `max_qa_steps`. Luôn in ra danh sách tag đã gộp vào mỗi dòng.
  - File v2 không có `llm_cache` thì in cảnh báo.
  - Thêm `run_started` (thời điểm chạy) và chế độ `thinking` của proxy vào summary của `run_colab.py`, để sau này phân biệt được lượt nào chạy bằng model nào.

**b) `--pool_runs "_new\d+$"` có gộp đúng không?**
- T²RAG gốc `dev50_newmodel_new1` và `_new2`: **gộp đúng**, hiện "(TB 2 lượt)".
- T²RAG+ model mới: hai lượt mang tag `dev50_plus_b_s1_s2_s3_s4_r2` và `dev50_newmodel_plus_b_s1_s2_s3_s4_new2` có **gốc khác nhau**, nên **không gộp được** với bất kỳ regex hậu tố nào.
- Ngoài ra, mỗi lần chạy `make_table` chỉ dùng được một regex: dùng `_new` thì các lượt `_r1`/`_r2` cũ không được gộp nữa.
- **Cách sửa:**
  - Cho phép regex dạng `"_(r|new)\d+$"` (code hiện tại đã nhận được, chỉ cần ghi vào tài liệu).
  - Thêm `--pool_map file.json` dạng `{"tên nhóm": ["file1", "file2"]}` để chỉ định thẳng các lượt cần gộp, dùng khi tag đặt không đều.
  - Không được đổi tên file trên Drive, vì thư mục đó chỉ đọc.

**Thêm (nhỏ):** file v2 thiếu `summary.method` sẽ nhận `method = "unknown"`. Nếu có nhiều phương pháp như vậy, chúng sẽ dồn vào **cùng một dòng** và ghi đè lên nhau theo qid. Cách sửa: suy ra method từ tên file, giống cách đã làm cho `dataset`. Cần mở thử một file v2 để biết các file đó có trường `method` không.

## 2.3 `run_colab.py`: `vi_tone_canonical`

**Kết luận: đúng.** Theo cách thiết kế, hàm chỉ **di chuyển dấu thanh**, không đổi chữ cái và không đổi loại dấu. Vì vậy hai từ khác nhau (khác chữ hoặc khác dấu) không bao giờ ra cùng một khoá. Đã kiểm tra:
- **Trên 4.281 từ của kho văn bản:** không từ nào cho kết quả khác khi chạy hàm hai lần; không có khoá nào ứng với hai cặp (chữ, dấu) khác nhau; đúng **17 từ** đổi, đều là cặp hai kiểu bỏ dấu (hoá/hóa, thuỷ/thủy, khoẻ/khỏe, "aí" → "ái"…).
- **Các từ đề bài đưa ra:** "khuya", "quyền", "giếng", "oai", "thuyền", "Nguyễn", "quỳnh" giữ nguyên.
- **Các cặp hai kiểu bỏ dấu đều ra cùng một khoá:** "óai"/"oái", "khủyu"/"khuỷu", "ngòai"/"ngoài", "qúy"/"quý", "cuả"/"của", "uý"/"úy".
- **Tên nước ngoài và số:** "jaya", "sinhavarman", "1288", "kỷ13" không bị lỗi.

**Hai điểm nhỏ:**
- Hàm **không xử lý chữ in hoa** khi gọi trực tiếp: "HOÀ" và "HÒA" giữ nguyên nên ra hai khoá khác nhau. Qua `normalize()` thì không sao, vì `normalize()` đã chuyển chữ thường trước. Nên ghi chú trong docstring hoặc thêm `.lower()`.
- Từ nước ngoài có một dấu cũng bị dời dấu ("josé" → "jóse"). Việc này không gây trùng khoá và chỉ ảnh hưởng khi chấm điểm, nên vô hại.

## 2.4 `src/TRAG_plus.py`: S5

- **Tắt S5 thì prompt có giống từng ký tự v6.1? Đúng.** `final_qa()` cũ chỉ được đổi tên thành `_final_qa_s3()` và giữ nguyên nội dung. Khi tắt S5, `final_qa()` trả thẳng kết quả của hàm đó. `_reset_query_state` chỉ thêm 2 bộ đếm, không đổi prompt nào. Test `test_without_s5_nothing_changes` và 67/67 test đều đạt.
- **Prompt hỏi lại có lộ đáp án vàng không? Không.** Prompt chỉ gồm câu hỏi, các manh mối do model tự sinh, đoạn văn bằng chứng S3 lấy từ kho (`_last_final_evidence`) và câu trả lời cũ. TRAGPlus không bao giờ nhận đáp án vàng.
  - Lưu ý thiết kế: câu "Do not answer that the information is missing" ép model **luôn phải đoán**. Điều này đổi hành vi từ chối trả lời, nên cần ghi rõ trong báo cáo nếu dùng S5.
- **Lỗi nhỏ:** mẫu `ABSTAIN` có nhánh `^\W*(… n/?a …)\b`. Đầu vào "Na Uy" (một đáp án hợp lệ) bị coi là từ chối, và S5 gọi lại model không cần thiết. Cách sửa: chỉ nhận `n/a` có dấu "/" (`n/a\b`), hoặc yêu cầu cả câu trả lời chỉ là "na".

## 2.5 `data_vi/gw_proxy.py`

**a) Pool 64 luồng có đầy và chặn không? Có thể.**
- **Cơ chế:** khi một lời gọi quá `deadline`, code chỉ ngừng chờ, còn luồng vẫn chạy tiếp cho tới khi HTTP xong (theo ghi chú trong code, có lời gọi kéo dài 290–990 giây). Hết 64 luồng thì lời gọi mới **phải xếp hàng**. Trong khi đó `future.result(timeout=deadline)` tính giờ **từ lúc xếp hàng**, nên lời gọi mới có thể hết hạn **trước khi kịp được gửi đi**. Nó bị ghi lỗi "deadline" rồi thử lại, càng làm hàng dài thêm.
- **Khi nào xảy ra:**
  - T²RAG chạy tuần tự (một lời gọi mỗi lúc): khi gateway trục trặc, mỗi 180 giây sinh thêm một luồng bị bỏ dở; mỗi luồng tồn tại ≤ 990 giây; vậy cùng lúc chỉ khoảng 6 luồng. **Không đầy.**
  - Lúc nhiều lời gọi song song (bước trả lời của HippoRAG/Standard chạy theo lô, hoặc hai notebook dùng chung một proxy) mà gateway trục trặc: ví dụ 16 luồng × 990/180 ≈ 88 > 64. **Có thể đầy.**
- **Cách sửa:**
  1. Khi hết hạn thì gọi `future.cancel()`: lời gọi còn đang xếp hàng sẽ bị huỷ, không bao giờ được gửi đi, nên không bị tính tiền.
  2. Tính deadline **từ lúc lời gọi bắt đầu chạy**, không tính từ lúc xếp hàng.
  3. Ghi số luồng đang bị bỏ dở vào `/v1/usage` để theo dõi.

**b) Deadline nên đặt bao nhiêu?**
- Lời gọi bị bỏ dở **vẫn bị tính tiền**. Nếu deadline ngắn hơn thời gian trả lời thật, ta trả tiền hai lần cho cùng một câu.
- **Đề xuất:** `--deadline 300` (bằng `--timeout` mặc định) khi `thinking=off`; ≥ 420 giây khi dùng `--thinking default`. Mặc định hiện tại 180 giây (notebook truyền `--timeout 180`) là ngắn so với các lượt suy nghĩ khoảng 200 giây.
- Notebook nên truyền rõ `--deadline 300` thay vì để mặc định theo `--timeout`.

## 2.6 Notebook và công cụ mới

- **Mục 3.4 và 4 chạy được mà không cần các ô trước không? Được, với điều kiện đã chạy phần 0.**
  - Cả hai đọc `DEV_RUNS`/`TEST_RUNS` qua `globals().get(...)` và có cách tìm file dự phòng bằng glob.
  - Mục 3.4 gọi `run_batches` (**tốn tiền**), nên cần thêm ô proxy và ô chọn model (để có `COMMON`).
  - Mục 4 chỉ cần ô helpers (để có `LLM_LABEL`, `backup`) và không gọi model.
- **Glob ở mục 4 có chỉ lấy file đã gộp không?**
  - Glob 1 `vnhistory_*_{LLM_LABEL}_test116_*.json` **chỉ lấy file đã gộp (v6)**, vì tên file theo lô có dạng `…_{LLM_LABEL}_from50_10q_test116…`, không khớp mẫu. Đúng.
  - Glob 2 `vnhistory_trag_{LLM_LABEL}_*test116*.json` (T²RAG gốc, file v2) **lấy cả file theo lô**. Điều này cố ý: Cường dặn không dùng file `_merged_` của v2, và `make_table` tự ghép các lô cùng tag. Kết quả đúng.
  - **Cần kiểm tra:** lượt 2 của T²RAG gốc mang tag gì? Nếu không kết thúc bằng `_r2` (ví dụ `test116_nocache`), `--pool_runs` sẽ không gộp nó. Khi đó baseline trong bảng mục 4 chỉ có **1 lượt**, trong khi T²RAG+ có 2 lượt. Kết quả p sẽ khác với số trong báo cáo (bảng ghi T²RAG gốc là trung bình 2 lượt).
- **`purge_cache_tail.py`:** có chạy thử (dry run) và sao lưu như mô tả. Mình không chạy với cache thật.

## Đề xuất (chờ Cường quyết, chưa sửa code)
1. `merge_results.py`: thêm các trường cấu hình vào `SAME`, kèm test. (nên sửa)
2. `make_table.py`: chặn gộp các lượt dùng cùng cache hoặc khác cấu hình; thêm `--pool_map`; suy ra method cho file v2. (nên sửa, trước khi làm bảng cuối)
3. `gw_proxy.py`: gọi `future.cancel()`, tính deadline từ lúc bắt đầu chạy, mặc định 300 giây; notebook truyền `--deadline 300`. (nên sửa)
4. `run_colab.py`: ghi `run_started` và chế độ `thinking` vào summary. (nên sửa, chỉ áp dụng cho các lượt mới)
5. `TRAG_plus.py`: sửa mẫu "Na Uy" trong `ABSTAIN` (nhỏ; S5 mặc định tắt). `vi_tone_canonical`: thêm `.lower()` hoặc ghi chú (nhỏ).

Nếu Cường đồng ý, mình làm các sửa 1–4 trên nhánh `hoang/weekend-2111`, mỗi sửa một commit, kèm test. Không sửa nào làm đổi prompt hay kết quả truy hồi, nên cache cũ vẫn dùng được.

Tiền API đã dùng: **0 USD**.

# Kiểm tra chuyển sang sách khác và mở rộng benchmark ML42

## Long Thư Tịnh Độ Văn

Bộ phát triển gồm 14 câu hỏi số trang, theo bảy cặp đối chứng từ năm nhóm tên kinh. Mỗi cặp dùng hai gợi ý giống nhau. Thay đoạn chủ đề làm đổi phương án đúng. Các trích dẫn được đọc trực tiếp trên PDF bản Việt vì lớp chữ có lỗi mã hóa. Tệp chú giải giữ mã bản ghi, trang PDF, tên kinh in trên trang và vế đã đối chiếu. Chỉ mục tìm kiếm gồm 3.320 bản ghi có tiếng Việt. [Chú giải phát triển](../data/long-thu-transfer.tsv)

So sánh dưới đây dùng riêng 20 câu hỏi số trang của Vi Chánh để giữ cùng loại đầu ra. Các hàng duyệt đồ thị tính cả đáp án và đường dẫn. Qwen chọn một trong hai đoạn đã liên kết và đọc số trang tương ứng.

| Cấu hình | Vi Chánh | Long Thư |
| --- | ---: | ---: |
| TF–IDF khi ẩn đoạn chủ đề | 10/20 | 7/14 |
| Qwen khi ẩn đoạn chủ đề | 10/20 | 7/14 |
| Qwen khi có đoạn chủ đề | 13/20 | 7/14 |
| Duyệt đồ thị khi có sẵn mã ứng viên | 20/20 | 14/14 |
| Tự tìm đoạn ứng viên rồi duyệt đồ thị | 10/20 | 3/14 |
| Lọc ứng viên theo tên nguồn trích rồi duyệt đồ thị | 9/20 | 1/14 |

Quy tắc `Sách … viết:` của Vi Chánh nhận diện 0 trích dẫn ở Long Thư. Cấu hình giữ nguyên quy tắc này từ chối cả 14 câu. Sau khi bổ sung cách ghi tên kinh và các động từ dẫn của Long Thư, bộ trích cạnh nhận diện được 26 bản ghi. Đây là phép thử chuyển sách có điều chỉnh bộ nhận dạng trích dẫn, với Qwen và bộ duyệt đồ thị được dùng lại.

Lọc ứng viên theo nguồn nâng top-1 tìm đúng đoạn trên Long Thư từ 3/14 lên 9/14 và top-5 từ 3/14 lên 13/14. Tuy nhiên, năm câu có cả hai gợi ý trỏ tới cùng một bản ghi. Đường dẫn không thể xác định được phương án ở những câu đó. Trên Vi Chánh, kết quả 14/40 lên 20/40 của toàn bộ test gồm cả câu chép vế tiếng Việt. Riêng câu hỏi số trang giảm từ 10/20 xuống 9/20. [Kết quả toàn bộ test Vi Chánh](final-results.md)

### Cải thiện tìm đoạn trên bộ phát triển

Mỗi gợi ý được chấm với 26 bản ghi có nguồn trích nhận diện được. Hệ thống gán hai gợi ý đồng thời. Một đoạn phải dẫn cùng kinh với đoạn chủ đề, đoạn còn lại phải dẫn kinh khác, và đoạn chủ đề được loại khỏi ứng viên. Với mỗi cách gán, hệ thống chọn hai đoạn có tổng điểm cao nhất rồi dùng bộ duyệt đồ thị hiện có để lấy số trang và đường dẫn.

Phương án có ngữ cảnh thêm tối đa hai bản ghi liền kề về mỗi phía, trong cùng trang PDF và cùng mục, dừng khi gặp một bản ghi trích dẫn khác. Qwen3-Reranker-0.6B chấm nội dung gợi ý với đoạn có ngữ cảnh. Hệ thống cộng nghịch đảo thứ hạng TF–IDF và Qwen theo công thức `1 / (10 + rank)` cho mỗi thứ hạng, tính từ 1. Thuật toán nhận gợi ý, bản ghi chủ đề và cạnh nhận diện từ corpus. Mã đoạn đáp án của bộ chú giải chỉ dùng để chấm kết quả của các phương án mới.

| Cấu hình tự tìm đoạn | Đúng phương án A/B | Đúng cả số trang và đường dẫn | Hai gợi ý cùng trỏ một đoạn |
| --- | ---: | ---: | ---: |
| TF–IDF, lấy đoạn hạng đầu cho mỗi gợi ý | 3/14 | 3/14 | 0/14 |
| Lọc theo nguồn rồi lấy đoạn hạng đầu | 2/14 | 1/14 | 5/14 |
| Gán cặp đồng thời, TF–IDF | 14/14 | 9/14 | 0/14 |
| Gán cặp đồng thời, TF–IDF có ngữ cảnh | 14/14 | 9/14 | 0/14 |
| Gán cặp đồng thời, TF–IDF và Qwen có ngữ cảnh | 14/14 | **13/14** | **0/14** |

Ở `long-thu-01-B`, gán đồng thời sửa lỗi hai gợi ý cùng trỏ tới trang 24. Câu `long-thu-02-B` cần thêm một lượt kiểm tra vì trang 31 về các Bồ Tát và trang 44 về Đại Y Vương cùng dẫn Đại A Di Đà. Nếu Qwen nghiêng về “no” hoặc hòa khi chấm ứng viên đã gán với ngữ cảnh đầy đủ, hệ thống chấm lại các đoạn cùng dẫn kinh đó. Đầu vào lượt này bắt đầu sau động từ dẫn và giữ tối đa hai bản ghi tiếp nối trong phạm vi trang và mục. Hệ thống chỉ thay đoạn khi phiên bản tập trung có điểm log-odds `yes − no` dương. Cách này sửa `long-thu-02-B` từ trang 31 sang trang 44 trong lượt chạy lại bộ phát triển, đạt **14/14** cả số trang và đường dẫn. Mốc top-1 và top-5 vẫn đo danh sách trước bước kiểm tra này.

### Tập test Long Thư

Tập test gồm 16 câu số trang, theo tám cặp từ 16 đoạn trích trên 14 trang PDF và bảy tác phẩm. Mỗi cặp có một câu đáp án A và một câu đáp án B. Toàn bộ mã bản ghi, trang PDF, vế trích và gợi ý trong phần chú giải tách khỏi 14 câu phát triển. Hai tác phẩm đã xuất hiện trong bộ phát triển. Năm tên nguồn còn lại nằm ngoài danh mục của bộ nhận dạng ban đầu. Mỗi tên kinh và vế dẫn được đối chiếu trực tiếp trong ấn bản PDF đã ghim. Khi tên kinh và vế dẫn ở hai bản ghi, tệp chú giải giữ cả hai mã. [Chú giải test](../data/long-thu-test.tsv) · [Hash dữ liệu, mã chạy và checkpoint của lượt đầu](../data/long-thu-test-lock.json)

| Cấu hình trên test | Đúng A/B | Đúng phương án và trang | Đúng trang và đường dẫn | Từ chối |
| --- | ---: | ---: | ---: | ---: |
| TF–IDF khi ẩn đoạn chủ đề, có mã ứng viên | 8/16 | 8/16 | — | 0 |
| Qwen khi ẩn đoạn chủ đề, có mã ứng viên | 8/16 | 7/16 | — | 0 |
| Qwen khi có đoạn chủ đề và mã ứng viên | 12/16 | 11/16 | — | 0 |
| Tự tìm từng ứng viên rồi duyệt | 0/16 | 0/16 | 0/16 | 16 |
| Lọc theo nguồn rồi tìm từng ứng viên | 1/16 | 0/16 | 0/16 | 15 |
| Gán cặp với TF–IDF | 4/16 | 2/16 | 2/16 | 10 |
| Gán cặp với TF–IDF có ngữ cảnh | 6/16 | 4/16 | 4/16 | 10 |
| Gán cặp với TF–IDF và Qwen có ngữ cảnh | 4/16 | 4/16 | 4/16 | 10 |
| Gán cặp và kiểm tra lại lời trích | 4/16 | 4/16 | **4/16** | 10 |
| Có sẵn mã ứng viên, dùng cạnh tự trích | 6/16 | 6/16 | 6/16 | 10 |
| Có sẵn mã ứng viên và cạnh đã đối chiếu PDF | 16/16 | 16/16 | 16/16 | 0 |

Bộ nhận dạng ban đầu tạo đúng cạnh nguồn và cạnh đoạn đích ở 6/16 câu. Pipeline đúng cả trang lẫn đường dẫn ở 4/6 câu này. Ở hai câu còn lại, đoạn đúng nằm ngay trước hoặc sau cụm dẫn trong bản ghi lân cận. Khi dùng Qwen, pipeline chọn nhầm trang 58, nơi tác giả nhắc cả Đại A Di Đà lẫn Thập Lục Quán, vì bộ trích cạnh chỉ ghi Thập Lục Quán cho đoạn đó. Mười câu từ chối có nguồn chủ đề nằm ngoài danh mục nhận dạng. Bước kiểm tra lời trích sửa một câu phát triển và giữ nguyên 4/16 trên test. Đối chứng Qwen có đoạn chủ đề chọn đúng 12 phương án, trong đó một đoạn đúng trải qua hai trang theo corpus nên bộ đọc trang tự động không trả số.

Giao thức giữ chỉ mục đầy đủ của cùng một ấn bản, với các câu và trang bằng chứng đã tách khỏi bộ phát triển. Cỡ mẫu nhỏ và các câu phụ thuộc theo cặp. Kết quả 16/16 với cạnh và mã đã đối chiếu đo bước duyệt đồ thị khi đã có đủ dữ liệu. Các cấu hình tự tìm đoạn chỉ dùng bản ghi chủ đề, gợi ý và cạnh tự trích. Hash được chốt trước lượt chấm test.

### Mở rộng nhận dạng tên nguồn

Bộ nhận dạng mới tìm tên viết hoa sau `Kinh` hay `Sách`, hoặc trước hậu tố `Kinh`, kết hợp với động từ dẫn hoặc chỉ mục quyển, phẩm, chương, đoạn. Nó gom một số biến thể viết tên như `Sách Châu Dịch` và `Kinh Dịch` và bỏ qua cụm dẫn chung nhiều tác phẩm, như ở trang 58. Khi một bản ghi trải qua nhiều trang, hệ thống tìm vị trí cụm dẫn trong lớp chữ theo trang của corpus giữa kỳ. Cách này định vị lời dẫn Châu Dịch ở trang 21. Với cụm dẫn ở sau lời trích như ở trang 70, Qwen chấm nội dung đứng trước cụm dẫn.

Bộ câu hỏi, đáp án và checkpoint Qwen giữ nguyên giữa hai lần chấm. Lượt kiểm tra lời trích tiếp tục chuẩn hóa câu chứa cụm dẫn theo cách cũ. Trên bộ phát triển, pipeline đạt 14/14 đường dẫn và trả đúng trang 44 cho `long-thu-02-B`. Bộ nhận dạng được sửa sau khi xem các lỗi trên test nên kết quả dưới đây là đánh giá lại trên 16 câu đã biết. [Mã nhận dạng](../scripts/long_thu_sources.py) · [Hash bản đánh giá lại và lớp chữ](../data/long-thu-attribution-lock.json)

| Chỉ số trên bộ test | Nhận dạng ban đầu | Nhận dạng theo cụm dẫn |
| --- | ---: | ---: |
| Bản ghi có nguồn trong chỉ mục | 26 | 50 |
| Tên nguồn khác nhau trong chỉ mục | 5 | 24 |
| Có đúng nguồn ở cả đoạn chủ đề và đoạn đáp án | 6/16 | 16/16 |
| Gán cặp có ngữ cảnh, chỉ dùng TF–IDF, đúng trang và đường dẫn | 4/16 | 13/16 |
| Gán cặp có Qwen, đúng phương án và trang | 4/16 | 16/16 |
| Gán cặp có Qwen, đúng trang và đường dẫn | 4/16 | 15/16 |
| Từ chối ở cấu hình Qwen | 10/16 | 0/16 |

Với câu `long-thu-test-02-A`, hệ thống xác định đúng nguồn Lăng Nghiêm và số trang 144. Nó chọn mục dẫn “Kinh Lăng Nghiêm quyển 1” thay cho đoạn cùng trang nói về vọng tưởng tan đi, nên mất điểm đường dẫn. Khi có sẵn mã ứng viên, các cạnh tự trích đã đủ để duyệt đúng 16/16 câu. Bước chấm Qwen có hoặc không có lượt kiểm tra lại lời trích đều đạt 15/16 đường dẫn trong lần chạy lại này.

### Phân biệt đoạn cùng nguồn trên cùng trang

Sau khi đã liên kết một gợi ý với ứng viên, hệ thống lấy các đoạn trích có cùng tên nguồn và số trang PDF trong chỉ mục. Trong nhóm này, nó dùng điểm Qwen chấm riêng lời trích, gồm cả phần diễn nghĩa trong cửa sổ trích dẫn. Đoạn thay thế phải có điểm dương và cao hơn đoạn đang chọn. Mã đoạn chủ đề bị loại khỏi danh sách. Cách này giữ nguyên tên nguồn và trang, đồng thời kiểm tra nội dung làm bằng chứng ngay cả khi điểm Qwen của đoạn có ngữ cảnh đã dương.

Trên cùng 16 câu và cùng checkpoint, số câu đúng cả trang lẫn đường dẫn tăng từ **15/16 lên 16/16**. Câu `long-thu-test-02-A` giữ đáp án trang 144 và chuyển sang đúng đoạn Lăng Nghiêm nói về vọng tưởng tan đi. Cả 16 đường dẫn có đủ ba cạnh. Lượt đánh giá này dùng lại tập câu đã dùng để phân tích lỗi.

### Tập kiểm tra tổng quát hóa trên trích dẫn mới

Lần chấm này dùng 14 câu mới theo bảy cặp đổi đoạn chủ đề. Tập chú giải có 14 đoạn trên 11 trang PDF, thuộc năm tác phẩm. Sáu đoạn trích lời kinh và tám đoạn dẫn chiếu tên tác phẩm trong phần bình luận hoặc câu chuyện. Ba tác phẩm lần đầu xuất hiện trong chú giải. Từng tên nguồn và đoạn bằng chứng được đối chiếu trực tiếp trên PDF. Tập mới tách khỏi cả dev và test trước theo mã bản ghi, trang PDF, gợi ý và vế bằng chứng. Hai lời dẫn Di Đà Sớ Sao cùng ở trang 14, trong đó lời thứ hai dùng cụm “trong kinh ấy”. [Tập câu mới](../data/long-thu-holdout.tsv)

Ở lượt đầu, nhóm giữ cố định mã nhận dạng, bộ tìm đoạn, chỉ mục ấn bản và checkpoint Qwen. Script kiểm tra độ tách biệt, xác thực hash và gọi lại pipeline cũ. Nhóm chốt dữ liệu trước lượt chấm đầu để thử khả năng chuyển sang đoạn và cách dẫn nguồn mới trong cùng ấn bản. [Mã chạy tập mới](../scripts/long_thu_holdout.py) · [Hash dữ liệu và mã chạy hiện tại](../data/long-thu-holdout-lock.json)

| Chỉ số | Test đã dùng để phân tích lỗi | Tập mới với pipeline cố định |
| --- | ---: | ---: |
| Nhận đúng nguồn của đoạn chủ đề | 16/16 | 4/14 |
| Nhận đúng nguồn của đoạn đáp án | 16/16 | 4/14 |
| Nhận đúng nguồn ở cả hai đoạn | 16/16 | 0/14 |
| Đúng cả trang và đường dẫn khi tự tìm đoạn | 16/16 | 0/14 |
| Số câu từ chối khi tự tìm đoạn | 0 | 13 |
| Qwen chọn đúng phương án và trang khi có mã ứng viên và thấy đoạn chủ đề | 12/16 | 11/14 |
| Qwen chọn đúng phương án và trang khi có mã ứng viên và ẩn đoạn chủ đề | 8/16 | 7/14 |
| Duyệt đúng đường dẫn khi có mã ứng viên và cạnh đã kiểm chứng | 16/16 | 14/14 |

Bộ nhận dạng lấy đúng nguồn ở 4/6 đoạn có lời trích và 0/8 đoạn dẫn chiếu tên tác phẩm. Hai lời trích bị bỏ sót gồm câu hồi chỉ “trong kinh ấy” ở trang 14 và lời Kinh Lăng Già ở trang 130, nơi tên kinh cách động từ dẫn bởi phần nêu người nói và người nghe. TF–IDF dò trực tiếp trên toàn chỉ mục đưa đoạn đáp án vào top-5 ở 8/14 câu. Câu duy nhất pipeline trả lời, `long-thu-holdout-05-B`, gán nhầm đoạn ở trang 43 cho gợi ý về việc dùng tiền mua giấy chép kinh ở trang 73.

Kết quả cho thấy độ phủ cạnh nguồn suy giảm khi kiểu dẫn thay đổi, kể cả ở hai lời trích trực tiếp. Không câu nào trong tập mới có đồng thời hai cạnh nguồn cần thiết để khớp đường dẫn. Cỡ mẫu là bảy cặp và có tám dẫn chiếu tên tác phẩm, vì vậy tỷ lệ này phản ánh phép thử các cách dẫn đã chọn trong cùng ấn bản.

### Đánh giá lại sau khi mở rộng nhận dạng dẫn nguồn

Bộ nhận dạng bổ sung ba kiểu cấu trúc. Cụm như “Trong Kinh Lăng Già, … bảo rằng” cho phép tên nguồn cách động từ dẫn bởi phần nêu người nói và người nghe. Những động từ như đọc, tụng, chép, mượn và tin được dùng để nhận diện dẫn chiếu tên tác phẩm trong lời kể. Cụm hồi chỉ như “trong kinh ấy” được gắn với nguồn đã nhận diện gần nhất trong tối đa hai bản ghi trước, trong cùng trang và cùng mục. Hệ thống dừng tìm nguồn cho cụm hồi chỉ khi gặp danh sách nhiều nguồn được nêu cùng nhau. Với dẫn chiếu trong lời kể, cửa sổ chấm giữ cả phần câu chứa hành động và tên nguồn. [Mã nhận dạng nguồn](../scripts/long_thu_sources.py)

Các phương án dùng cùng 14 câu, đáp án, cơ chế xếp hạng và checkpoint. Đây là lượt chấm lại sau khi dùng các lỗi của 14 câu để mở rộng bộ nhận dạng.

| Chỉ số trên cùng 14 câu | Bộ nhận dạng ban đầu | Bản mở rộng |
| --- | ---: | ---: |
| Bản ghi có nguồn trong chỉ mục | 50 | 67 |
| Nhận đúng nguồn của đoạn chủ đề | 4/14 | 14/14 |
| Nhận đúng nguồn của đoạn đáp án | 4/14 | 14/14 |
| Có đủ hai cạnh nguồn đã nhận đúng | 0/14 | 14/14 |
| Đúng trang và đường dẫn với TF–IDF có ngữ cảnh | 0/14 | 14/14 |
| Đúng trang và đường dẫn với Qwen | 0/14 | 14/14 |
| Số câu Qwen từ chối trả lời | 13 | 0 |

Bản mở rộng nhận đúng 6/6 đoạn trích lời và 8/8 đoạn dẫn chiếu. Đường dẫn cho câu về “trong kinh ấy” lưu thêm mã đoạn gọi tên Di Đà Sớ Sao. TF–IDF có ngữ cảnh đạt cùng điểm với Qwen sau khi có đủ cạnh nguồn trên bộ 14 câu này.

Chạy thêm bản mở rộng trên bộ 16 câu cũ giữ điểm đúng cả trang và đường dẫn ở 16/16. Số câu chứa đoạn đích trong top-5 trước khi gán cặp giảm từ 16/16 xuống 15/16. Bước gán cặp và kiểm tra lời trích vẫn tìm đúng đoạn ở cả 16 câu.

### Kiểm tra độc lập lần hai

Tập mới gồm 12 câu hỏi số trang theo sáu cặp, từ sáu nguồn trên tám trang. Các đoạn kiểm tra bao gồm lời dẫn gọi tên tác phẩm và nội dung mà tên nguồn nằm ở đầu hoặc cuối câu chuyện. Có tám câu mà đoạn chủ đề và đáp án nằm cùng trang, nên chỉ số chính yêu cầu khớp cả số trang lẫn bản ghi trong đường dẫn. Bảng kiểm tra riêng phần nhận dạng dùng 15 bản ghi trên 14 trang khác. Trong đó tám bản ghi có một nguồn xác định, còn bảy bản ghi gồm tên trong danh mục, nhiều nguồn cùng được nêu, nguồn chung hoặc từ dễ nhầm với tên kinh. [Câu hỏi và bằng chứng](../data/long-thu-independent-qa.tsv) · [Chú giải kiểm tra nguồn](../data/long-thu-independent-sources.tsv)

Hai phần dùng trang, bản ghi và vế dẫn tách khỏi cả ba bộ trước. Các đoạn và tên nguồn được đối chiếu trực tiếp trên PDF. Chú giải và mã chạy được khóa trước khi tính điểm, với cùng chỉ mục, bộ nhận dạng mở rộng, bộ xếp hạng và checkpoint Qwen. Cả hai phần đều dùng cùng ấn bản Long Thư. [Mã chạy](../scripts/long_thu_independent.py) · [Hash dữ liệu và mã chạy](../data/long-thu-independent-lock.json)

| Chỉ số trên tập độc lập | Kết quả |
| --- | ---: |
| Đúng trang và đường dẫn khi tự tìm đoạn với Qwen | 0/12 |
| Số câu từ chối trả lời | 12/12 |
| Nhận đúng nguồn ở đoạn chủ đề | 3/12 |
| Nhận đúng nguồn ở đoạn đáp án | 3/12 |
| Nhận đúng nguồn ở cả hai đoạn | 0/12 |
| Duyệt đúng khi có mã ứng viên và cạnh đã kiểm chứng | 12/12 |
| Nhận đúng tên nguồn và trang trong kiểm tra nhận dạng | 3/8 |
| Để trống đúng trường nguồn ở trường hợp thiếu một tên nguồn xác định | 7/7 |

Ba nguồn được nhận ra trong kiểm tra nhận dạng là Tịnh Danh, Hoa Nghiêm và Bát Nhã. Các trường hợp bị bỏ sót gồm tên sách xuất hiện trong cụm “Tịnh độ truyện”, các chú thích xuất xứ ở cuối chuyện như Bửu Châu tập và truyện Vãng sanh, cách viết “kinh thơ” và tên chú Quán Thế Âm. Bộ nhận dạng cũ và bản mở rộng có cùng độ phủ cạnh trên câu hỏi và cùng điểm kiểm tra tên nguồn. Với mã ứng viên đã biết, Qwen chọn đúng phương án và trang ở 5/12 câu khi thấy đoạn chủ đề và 6/12 khi ẩn đoạn chủ đề. Khi cấp đủ cạnh đã kiểm chứng, bộ duyệt trả đủ 12 đường dẫn.

Kết quả 14/14 ở lượt trước đo lại những dạng dẫn đã được dùng để sửa pipeline. Trên các đoạn mới, việc thiếu cạnh nguồn tiếp tục ngăn hệ thống tìm đường dẫn. Phép thử độc lập có sáu cặp, nhấn vào dẫn nguồn theo ngữ cảnh và ghi nguồn ở cuối đoạn, nên số liệu giới hạn ở các dạng được chọn.

### Nhận dạng nguồn ghi cuối đoạn

Bản mới nhận các cụm ghi nguồn ở cuối lời kể như “Sự tích này rút trong bộ …” và chú thích trong ngoặc như “(rút trong Bửu Vương Luận)”. Hệ thống đi ngược tối đa 12 bản ghi trong cùng mục đã phân đoạn, ở trang chứa chú thích hoặc trang ngay trước. Nó dừng khi gặp cạnh nguồn đã nhận diện, cụm liệt kê nhiều nguồn hoặc đầu một lời kể. Bằng chứng giữ cả trang của đoạn và trang ghi tên nguồn. Vì vậy, tên Bửu Vương Luận ở trang 61 được nối về đoạn mở đầu ở trang 60. Dòng chỉ ghi nguồn vẫn là bằng chứng cho cạnh. Với đoạn đã nối nguồn, hệ thống chấm riêng nội dung đoạn và giữ kết quả xếp hạng này ở bước kiểm tra cuối.

Tập 12 câu, 15 bản ghi kiểm tra tên nguồn, đáp án và checkpoint Qwen giữ nguyên. Lượt này chấm lại các ví dụ đã dùng để bổ sung quy tắc cho nguồn ghi cuối đoạn. [Mã nhận dạng](../scripts/long_thu_sources.py)

| Chỉ số trên cùng tập độc lập | Trước | Sau |
| --- | ---: | ---: |
| Bản ghi gắn được nguồn trong chỉ mục | 67 | 83 |
| Nhận đúng nguồn ghi cuối đoạn trong phần kiểm tra tên nguồn | 0/2 | 2/2 |
| Nhận đúng tên nguồn và trang trên toàn bộ phần kiểm tra tên nguồn | 3/8 | 5/8 |
| Để trống đúng khi thiếu một nguồn xác định | 7/7 | 7/7 |
| Có đủ hai cạnh nguồn cho câu hỏi | 0/12 | 2/12 |
| Đúng cả trang và đường dẫn với Qwen | 0/12 | 2/12 |
| Số câu từ chối | 12/12 | 10/12 |

Hai câu được giải mới là `long-thu-independent-01-A` và `long-thu-independent-05-B`. Cả hai dùng chú thích Bửu Vương Luận trang 61, với đáp án lần lượt ở trang 60 và 61. Phương án TF–IDF có ngữ cảnh đạt 2/12 trên cùng chỉ mục. Mười câu còn lại vẫn thiếu cạnh nguồn, trong đó có các trường hợp tên nguồn chỉ nằm ở đầu lời trích hoặc được nhắc dưới dạng tên chú. Phần nhận dạng vẫn bỏ sót Tịnh độ truyện, Kinh Thơ và Chú Quán Thế Âm.

### Gán nguồn cho cả đoạn trích

Cấu hình `scoped` tìm vị trí lời dẫn trong từng đoạn của lớp chữ PDF. Các bản ghi căn chỉnh nối tiếp nhận cùng nguồn khi khớp duy nhất trong cùng đoạn in và cùng mục. Phạm vi dừng ở lời dẫn mới, dấu đóng của lời trích được đánh dấu, lời bình có dấu hiệu chuyển giọng hoặc ranh giới đoạn. Mỗi cạnh kế thừa giữ mã bản ghi chứa lời dẫn. Ví dụ, câu về Thằng Đinh ở trang 36 giữ cạnh về Xuân Thu từ lời dẫn ở đầu đoạn. Bộ nhận dạng cũng xử lý mẫu “trong bộ …”, tên chú sau động từ tụng và các biến thể như “kinh thơ”. [Mã nhận dạng](../scripts/long_thu_sources.py)

Tập câu hỏi, đáp án và phần kiểm tra tên nguồn giữ nguyên. Vì cách dẫn trên tập này đã được dùng để phân tích lỗi, lượt chấm đo mức khắc phục trên các ví dụ đã biết.

| Chỉ số trên cùng tập 12 câu | Nguồn cuối đoạn | Có phạm vi đoạn |
| --- | ---: | ---: |
| Bản ghi được gắn nguồn trong chỉ mục | 83 | 174 |
| Nhận đúng tên nguồn và trang trong kiểm tra nhận dạng | 5/8 | 8/8 |
| Để trống đúng khi thiếu một nguồn xác định | 7/7 | 7/7 |
| Có đủ hai cạnh nguồn cho câu hỏi | 2/12 | 12/12 |
| Đúng trang và đường dẫn với mã ứng viên đã biết và cạnh tự trích | 2/12 | 12/12 |
| Đúng trang và đường dẫn khi tự tìm đoạn bằng TF–IDF có ngữ cảnh | 2/12 | 10/12 |
| Đúng trang và đường dẫn khi tự tìm đoạn với Qwen | 2/12 | 11/12 |
| Số câu từ chối với Qwen | 10/12 | 0/12 |

Với cùng checkpoint Qwen, đoạn đích đúng nằm trong năm ứng viên đầu ở cả 12 câu. Câu `long-thu-independent-01-A` vẫn trả sai trang vì một đoạn khác thuộc Bửu Vương Luận ở trang 61 được xếp trên đoạn mở đầu ở trang 60. Trên bộ 16 câu trước đó, cả hai cấu hình đều đủ cạnh nguồn cho 16/16 câu. Khi tự tìm đoạn bằng TF–IDF có ngữ cảnh, bản mở rộng có phạm vi đoạn đạt 9/16 so với 11/16 của bản chỉ thêm nguồn cuối đoạn. Trên bộ 14 câu, hai cấu hình đều đạt 14/14 với TF–IDF có ngữ cảnh.

### Kiểm tra đoạn mở đầu của lời kể

Ở trang 60, đoạn mở đầu kể cách hai người già dùng hạt lúa để đếm số lần niệm. Đoạn trang 61 nhắc lại hai người trong lời bình và cùng thuộc Bửu Vương Luận. Khi gợi ý hỏi về phần mở đầu, bước kiểm tra mới xét đoạn có dấu hiệu mở lời kể trong phạm vi cùng chú thích nguồn. Hệ thống đổi ứng viên nếu đoạn mở đầu có điểm TF–IDF ít nhất bằng ứng viên đang chọn và Qwen đánh giá nội dung phù hợp. [Mã xếp hạng](../scripts/long_thu_transfer.py)

Lượt chấm lại với cùng checkpoint Qwen đạt **12/12** đúng cả trang PDF và đường dẫn, tăng từ 11/12. Chỉ dự đoán `long-thu-independent-01-A` đổi từ trang 61 sang trang 60. Câu về đếm thóc vẫn khớp bản ghi và trang 61. Điểm kiểm tra nhận dạng giữ ở 8/8 nguồn có tên và 7/7 trường hợp cần để trống. Kết quả đo mức sửa lỗi trên bộ câu đã phân tích.

### Kiểm tra tổng quát hóa sau khi khóa pipeline

Bộ mới có 16 câu theo tám cặp trên 10 trang PDF. Mọi trang và bản ghi dùng cho lời trích, đoạn chủ đề và dấu hiệu ghi nguồn đều tách khỏi các bộ Long Thư trước. Tám nhóm nguồn gồm bảy nguồn chưa xuất hiện trong chú giải, và Đại A Di Đà dùng lời dẫn ở trang chưa đánh giá. Mẫu bao gồm lời trích trực tiếp, phần nối tiếp, lời giải nghĩa, tên văn bản trong lời kể, hồi chỉ và dẫn chéo giữa các quyển. Các trang được đối chiếu trực tiếp với PDF. Câu hỏi, mã chạy và checkpoint được khóa trước khi chấm. [Câu hỏi và bằng chứng](../data/long-thu-generalization.tsv) · [Mã chạy](../scripts/long_thu_generalization.py) · [Manifest](../data/long-thu-generalization-lock.json)

Mỗi cặp giữ nguyên hai gợi ý và đổi đoạn chủ đề. Cấu hình chính yêu cầu khớp phương án, số trang PDF và cả ba cạnh bằng chứng. Có 12 câu mà chủ đề và đáp án ở cùng trang và bốn câu nối qua trang khác. Khi được cung cấp trước trang của hai ứng viên, đối chứng chọn đoạn cùng trang với chủ đề trả đúng 12/16 câu và từ chối bốn câu khác trang. Điểm chính còn yêu cầu tìm đúng bản ghi và nguồn của đoạn đáp án. Đây là mẫu có chủ đích trong cùng ấn bản Long Thư.

| Cấu hình hoặc nhóm câu | Đúng cả trang và đường dẫn | Từ chối |
| --- | ---: | ---: |
| Tự tìm đoạn với Qwen, toàn bộ mẫu | 5/16 | 10/16 |
| Qwen trên nguồn chưa từng chú giải | 4/14 | 10/14 |
| Qwen trên nguồn đã chú giải, đoạn mới | 1/2 | 0/2 |
| Qwen khi chủ đề và đáp án khác trang | 0/4 | 4/4 |
| Gán cặp bằng TF–IDF có ngữ cảnh | 5/16 | 10/16 |
| Gán cặp bằng TF–IDF trên bản ghi | 6/16 | 10/16 |
| Có mã ứng viên và cạnh tự trích | 6/16 | 10/16 |
| Có mã ứng viên và cạnh đã đối chiếu PDF | 16/16 | 0/16 |

Đồ thị tự trích có đủ hai cạnh nguồn ở 6/16 câu. Hệ thống nhận cả hai đoạn thuộc Đại A Di Đà, Nho Thiên Nhĩ Nhã và Báo Ân. Nó nhận được câu trích Liệt Tử nhưng bỏ sót phần giải nghĩa. Cả hai đoạn của mỗi nguồn Khuyến Hiếu, Thiên Thơ, truyện bà Kinh Vương phu nhân và Chú chân ngôn Tịnh độ đều thiếu cạnh. Khi cung cấp mã ứng viên và cạnh đã đối chiếu PDF, bộ duyệt khớp cả 16 đường dẫn.

Qwen chọn đúng phương án và trang ở 6/16 câu. Trong đó câu `long-thu-generalization-03-B` trả đúng trang 40 nhưng trỏ tới dòng giới thiệu Kinh Đại A Di Đà, trong khi bằng chứng đích là bản ghi A Nan đặt câu hỏi. Điểm 5/16 trên mẫu mới cho thấy khả năng tổng quát hóa còn thấp, nhất là ở bước dựng cạnh nguồn. Điểm 12/12 trên mẫu trước đo các lỗi đã sửa trên bộ câu đó.

### Gán nguồn qua nhiều trang

Cấu hình `cross-page` dò cụm dẫn truyện trong các tiêu đề mục của lớp chữ PDF. Hệ thống cần một tiêu đề khớp duy nhất và dùng số quyển để phân giải khi lời dẫn có ghi. Đầu mục và đoạn dẫn được gắn vào cùng một nút nguồn. Cách này nối lời dẫn trang 98 với đầu truyện bà Kinh Vương phu nhân ở trang 85. Nó cũng tìm được liên kết từ trang 56 tới truyện ông Phòng Chữ ở trang 80 ngoài bộ 16 câu.

Với lời trì tụng, hệ thống nhận cụm nêu tên chân ngôn, rồi truy cụm hồi chỉ như “lời chân ngôn này” về bản ghi đã nêu tên. Phạm vi giới hạn trong cùng quyển, ở trang nêu tên hoặc trang kế tiếp, và dừng khi có tên chú khác. Áp dụng vào bộ 16 câu, nguồn Chú chân ngôn Tịnh độ ở trang 112 được nối với lời nhắc lại ở trang 113. Bằng chứng lưu trang của đoạn và trang của bản ghi dùng để giải tham chiếu. Bộ câu hỏi và các nhãn được giữ nguyên cho lần chấm sau sửa. [Mã gán nguồn](../scripts/long_thu_sources.py)

| Chỉ số trên cùng bộ 16 câu | Trước | Sau |
| --- | ---: | ---: |
| Có đủ hai cạnh nguồn | 6/16 | 10/16 |
| Qwen khớp cả trang và đường dẫn | 5/16 | 9/16 |
| Qwen khớp cả trang và đường dẫn ở câu khác trang | 0/4 | 4/4 |
| Qwen khớp cả trang và đường dẫn ở câu nguồn chưa từng chú giải | 4/14 | 8/14 |
| Số câu từ chối | 10/16 | 6/16 |

Với cùng checkpoint, cả bốn câu khác trang chuyển từ từ chối sang trả đúng cả trang và đường dẫn. Kết quả 12 câu cùng trang giữ ở 5/12. Sáu câu còn từ chối vẫn thiếu cạnh nguồn. Câu về A Nan vẫn trả đúng trang 40 nhưng chọn dòng dẫn thay vì bản ghi chứa câu hỏi. Lượt này đo mức sửa lỗi trên dữ liệu đã phân tích.

### Gán nguồn cho mục liệt kê, sách trong lời kể và lời giải nghĩa

Cấu hình `local-references` mở rộng ba trường hợp. Các bản ghi mô tả từng nhóm bài có ghi số lượng được gắn với tên tác phẩm ở đầu đoạn in, như hai nhóm bài của Khuyến Hiếu ở trang 96. Lời dẫn có tên sách trong một truyện được đối chiếu với tên sách đã giới thiệu trong cùng mục, như “Thiên Thơ” và “Thiên thơ” ở trang 135. Phần giải nghĩa được gắn với lời trích liền trước nếu cụm đang được giải nghĩa xuất hiện trong chính lời trích và nằm cùng đoạn in, như “dụng hình” trong lời dẫn Liệt Tử ở trang 146. Các cạnh kế thừa giữ bản ghi và trang của dấu hiệu gán nguồn. [Mã gán nguồn](../scripts/long_thu_sources.py)

| Chỉ số trên cùng bộ 16 câu | Trước | Sau |
| --- | ---: | ---: |
| Bản ghi gắn nguồn trong chỉ mục | 182 | 189 |
| Có đủ hai cạnh nguồn | 10/16 | 16/16 |
| Qwen khớp cả trang và đường dẫn | 9/16 | 15/16 |
| Qwen khớp phương án và trang | 10/16 | 16/16 |
| Qwen từ chối | 6/16 | 0/16 |
| TF–IDF có ngữ cảnh khớp cả trang và đường dẫn | 8/16 | 16/16 |

Cả sáu câu thiếu nguồn ở lượt trước đều trả đúng trang và đường dẫn với cùng checkpoint Qwen. Mười dự đoán còn lại giữ nguyên. Câu về A Nan vẫn trả đúng trang 40 nhưng sai bản ghi bằng chứng với Qwen. TF–IDF có ngữ cảnh chọn đúng bản ghi này. Lượt chấm giữ nguyên câu hỏi và nhãn, đo mức khắc phục trên bộ đã phân tích.

Trên bộ 12 câu trước, đối chứng TF–IDF có ngữ cảnh giảm từ 10/12 xuống 9/12 khi dùng chỉ mục mở rộng. Câu về mở đầu lời kể của Bửu Vương Luận chuyển từ trang 60 sang trang 61. Độ phủ cạnh nguồn của bộ này vẫn đủ cho 12/12 câu.

### Chọn bản ghi chứa bằng chứng trong lời trích

Ở câu `long-thu-generalization-03-B`, cửa sổ ngữ cảnh của lời dẫn Kinh Đại A Di Đà trên trang 40 chứa cả câu kể A Nan cất lời hỏi. Qwen xếp lời dẫn lên đầu dù hành động được hỏi nằm ở bản ghi tiếp theo. Hệ thống bổ sung bước đối chiếu khi ứng viên chỉ chứa lời giới thiệu nguồn. Nó xét các bản ghi nối tiếp đã được gắn với chính lời dẫn đó, cùng nguồn và cùng trang, rồi chọn bản ghi có điểm Qwen cao nhất trong số các bản ghi được đánh giá phù hợp. Dòng giới thiệu vẫn được lưu làm căn cứ gán nguồn. [Mã chọn bằng chứng](../scripts/long_thu_transfer.py)

Với cùng câu hỏi, nhãn và checkpoint Qwen, điểm khớp cả trang và đường dẫn tăng từ 15/16 lên **16/16**. Dự đoán ở câu A Nan giữ trang 40 và chuyển từ dòng giới thiệu `g1-long-thu-573c06d07dba` sang bản ghi chứa hành động đặt câu hỏi `g1-long-thu-5ae0fbf93a35`. Mười lăm dự đoán còn lại giữ nguyên. Đây là kết quả chấm lại trên bộ dùng để phân tích lỗi.

### Kiểm tra trên tám trang mới sau lần sửa cuối

Mẫu gồm 14 câu theo bảy cặp, có sáu nguồn chưa xuất hiện trong chú giải trước. Toàn bộ bản ghi và trang dùng cho đoạn chủ đề, đáp án và dấu hiệu gán nguồn đều tách khỏi các bộ cũ. Bằng chứng được đối chiếu trực tiếp trên PDF. Mẫu lấy từ những trang còn lại, gồm lời tự dẫn Long Thơ Tịnh Độ, lời bạt, nhắc đến một quyển văn trong truyện, kệ và bản dịch kệ. Các kệ không có nhan đề được nhận diện bằng người viết hoặc cách giới thiệu trên trang. Mã gán nguồn, chỉ mục và checkpoint giữ như ở commit `b797045`. [Câu hỏi và bằng chứng](../data/long-thu-fresh.tsv) · [Manifest](../data/long-thu-fresh-lock.json)

Sáu câu có chủ đề và đáp án khác trang. Hai câu trong số đó có phương án nhiễu nằm cùng trang với chủ đề. Khi được cấp trước trang của hai ứng viên, đối chứng cùng trang trả đúng 8/14 câu, sai hai câu và từ chối bốn câu. Mẫu kiểm tra cách gán nguồn ở các dạng văn bản này trong cùng ấn bản.

Toàn bộ văn bản của ấn bản vẫn nằm trong chỉ mục suy luận. Các chú giải mới chỉ dùng để kiểm tra và tính điểm. Mẫu giữ khung câu hỏi chung của Long Thư, trong đó từ “kinh” được dùng cho nguồn trích nói chung, kể cả kệ và lời bạt. Pipeline chính tìm đoạn dựa trên gợi ý và cạnh nguồn.

| Phép kiểm tra | Đúng cả trang và đường dẫn | Từ chối |
| --- | ---: | ---: |
| Pipeline Qwen đã khóa, toàn bộ mẫu mới | 0/14 | 14/14 |
| Trong đó, câu khác trang | 0/6 | 6/6 |
| Trong đó, câu cùng trang | 0/8 | 8/8 |
| Có mã ứng viên, dùng cạnh hệ thống tự trích | 0/14 | 14/14 |
| Có mã ứng viên và cạnh đã đối chiếu PDF | 14/14 | 0/14 |

Bộ trích nguồn bỏ sót cả 14 bản ghi. Ví dụ, bài kệ của Hoài Ngọc có nguyên văn ở trang 75 và bản dịch tiếp tục ở trang 76, còn lời bạt của Lưu Chương xác định tác giả ở dòng ký cuối. Tìm đoạn bằng TF–IDF trước khi lọc nguồn đưa bản ghi đúng vào top-5 ở 8/14 câu. Với mã ứng viên đã biết, đối chứng Qwen chọn đúng phương án và trang ở 8/14 câu khi thấy đoạn chủ đề và 7/14 khi ẩn đoạn đó. Trên mẫu này, việc thiếu cạnh khiến pipeline không trả được đường dẫn ngay cả khi cấp sẵn đoạn đúng. Kết quả 16/16 trên bộ trước đo mức khắc phục sau khi đã phân tích lỗi.

### Gán nguồn theo cấu trúc văn bản

Cấu hình `document-structure` lấy tên sách và tên tác giả từ lời tự giới thiệu để nối các cách gọi của cùng tác phẩm. Với lời bạt, dòng ký phải khớp tác giả hoặc biệt hiệu trong tiêu đề in, rồi các đoạn được gán trong phạm vi giữa tiêu đề và dòng ký. Với sách xuất hiện trong lời kể, câu xác định tác giả và mục đích nối bản ghi giới thiệu quyển sách với cụm “quyển này” bên cạnh. Với kệ, dấu hiệu mở đầu và kết thúc giới hạn phạm vi gán trong cùng mục và tối đa hai trang liền nhau, bao gồm cả bản dịch. Mỗi liên kết giữ dấu hiệu nguồn cùng bản ghi và trang liên quan khi suy ra từ đoạn khác. [Mã nhận dạng](../scripts/long_thu_sources.py)

Chỉ mục tăng từ 189 lên 249 bản ghi gán nguồn. Toàn bộ 189 gán nguồn cũ giữ nguyên. Đồ thị tự trích có đủ hai cạnh cho cả 14 câu khi cấp sẵn mã đoạn. TF–IDF có ngữ cảnh đạt 12/14 khi tự tìm đoạn, gồm 4/6 câu khác trang. Trên bộ 16 câu trước, cùng đối chứng TF–IDF giảm từ 16/16 xuống 15/16 khi dùng chỉ mục mở rộng. Câu về chú chân ngôn vẫn đúng trang 113 nhưng đổi sang bản ghi cùng trang.

| Chỉ số trên cùng 14 câu | Trước | Sau |
| --- | ---: | ---: |
| Có đủ hai cạnh nguồn | 0/14 | 14/14 |
| Qwen đúng phương án và trang | 0/14 | 14/14 |
| Qwen đúng cả trang và đường dẫn | 0/14 | 13/14 |
| Qwen đúng cả trang và đường dẫn ở câu khác trang | 0/6 | 5/6 |
| Số câu Qwen từ chối | 14/14 | 0/14 |

Lượt chạy dùng cùng checkpoint và giữ nguyên câu hỏi, nhãn và bằng chứng. Ở câu `long-thu-fresh-02-B`, Qwen trả đúng trang 149 nhưng chọn lời bạt của Diệu Hỷ về ích lợi của sách. Bản ghi cần tìm nằm trong lời bạt của Lưu Chương, nơi tác giả nói đọc sách giúp hiểu rõ điều khó hình dung. Kết quả 13/14 đo mức khắc phục trên mẫu đã phân tích lỗi.

### Kiểm tra các đoạn nhắc cùng một tác phẩm trên cùng trang

Sau bước nối hai gợi ý với đồ thị, Qwen so sánh các bản ghi nhắc cùng tác phẩm trên cùng trang khi mỗi bản ghi xác định được đoạn in chứa nó. Bước này dùng nguyên đoạn in và quy về cùng một cách gọi sách trong đầu vào của bộ xếp hạng để so sánh nội dung nhận xét. Bản ghi mới phải có điểm cao hơn, thuộc cùng nguồn và trang, đồng thời khác bản ghi chủ đề. [Mã kiểm tra](../scripts/long_thu_transfer.py)

| Chỉ số Qwen trên cùng 14 câu | Trước kiểm tra đoạn in | Sau kiểm tra đoạn in |
| --- | ---: | ---: |
| Đúng phương án và trang | 14/14 | 14/14 |
| Đúng trang và toàn bộ đường dẫn | 13/14 | **14/14** |
| Đúng trang và đường dẫn ở câu khác trang | 5/6 | **6/6** |
| Số câu từ chối | 0 | 0 |

Cùng checkpoint Qwen, chỉ `long-thu-fresh-02-B` đổi bản ghi. Đường dẫn cuối đi từ lời đề tên sách ở trang 16 qua nguồn Long Thơ Tịnh Độ đến đoạn “ai dè rành rành vậy” của Lưu Chương ở trang 149. Câu `long-thu-fresh-04-A` vẫn chọn đúng lời bạt của Diệu Hỷ trên trang đó. Tập câu và nhãn giữ nguyên. Đây là lượt chấm lại sau khi sửa lỗi trên chính mẫu 14 câu.

### Tập 20 câu độc lập sau khi khóa bước kiểm tra lời bạt

Mẫu gồm 10 cặp cân bằng A/B, lấy từ 14 trang PDF còn lại và 10 đơn vị nguồn chưa được chú giải. Bằng chứng đáp án, đoạn chủ đề, dấu hiệu gán nguồn và tiêu đề in đều tách khỏi các tập trước, kể cả bộ kiểm toán gán nguồn. Các vế thơ, câu chuyện có lời ghi người thuật, và mục văn xuôi nối qua hai trang được kiểm tra trực tiếp trên PDF. Tệp chú giải giữ tiêu đề và số trang khi nội dung thuộc một mục in. Mười câu cần nối sang trang khác và hai câu trong nhóm này có đoạn nhiễu cùng trang với chủ đề.

Bộ trích nguồn, bộ xếp hạng và bước kiểm tra bằng chứng giữ theo commit `e7566bd`. Toàn bộ corpus của ấn bản vẫn được lập chỉ mục để thực thi. Tên nguồn và mã đoạn trong chú giải dùng để chấm điểm và chạy đối chứng biết sẵn ứng viên. “Nguồn” trên tập này bao gồm mục có tiêu đề, bài kệ và truyện được thuật trong sách. Lượt đầu dùng khung câu hỏi kế thừa với từ “kinh”. Mẫu được chọn có chủ đích để kiểm tra các kiểu nguồn này. [Câu hỏi và bằng chứng](../data/long-thu-unseen.tsv) · [Manifest](../data/long-thu-unseen-lock.json)

| Lượt đầu trên tập độc lập | Khớp đáp án, trang và đường dẫn | Từ chối |
| --- | ---: | ---: |
| Qwen tự tìm ứng viên và duyệt đồ thị | **0/20** | 18 |
| TF–IDF có ngữ cảnh tự tìm ứng viên và duyệt đồ thị | 0/20 | 18 |
| Cấp mã ứng viên, dùng cạnh tự trích | 2/20 | 18 |
| Cấp mã ứng viên và cạnh đã đối chiếu PDF | 20/20 | 0 |

Qwen từ chối cả 10 câu cần nối qua trang. TF–IDF chưa lọc nguồn đưa đúng bản ghi vào top-5 ở 9/20 câu. Khi có mã ứng viên, Qwen chọn đúng phương án và trang ở 10/20 câu cả khi có và khi ẩn đoạn chủ đề. Đối chứng chỉ dựa vào vị trí trang của hai ứng viên đã liên kết chọn đúng 10 câu, chọn sai 2 và từ chối 8.

Hai câu đủ cạnh nguồn đều thuộc bài kệ của Duy Ngạn. Pipeline bỏ sót mục Khuyến y giả nối trang 91–92, bài kệ có lời dẫn “có làm bài kệ nói” ở trang 97, và truyện Trần Khí ghi người thuật ở trang 120. Với hai câu nguồn đã nhận đúng, Qwen chọn cùng một đoạn ở trang 80, trong khi chú giải đã khóa trỏ đến nguyên văn ở trang 79. Đoạn dự đoán ở trang 80 là bản dịch khớp gợi ý xin được bàn tay từ bi dìu về phía Tây của câu `long-thu-unseen-04-A`. Đoạn này không khớp gợi ý về câu mở đầu nhắc Quan Âm ở `long-thu-unseen-03-B`. Chấm bổ sung bằng cách chấp nhận bản dịch cho câu 04-A cho kết quả 1/20. Điểm khớp nhãn gốc vẫn là 0/20.

Kết quả trên mẫu này cho thấy mức khớp 14/14 sau sửa trên bộ trước chưa chuyển sang các dạng nguồn mới. Thiếu cạnh nguồn chặn phần lớn câu hỏi trước khi xếp hạng. Thứ hạng bằng chứng và việc có nhiều đoạn tương đương vẫn ảnh hưởng đến các câu có đủ cạnh.

### Chấm lại 20 câu với cách hỏi tự nhiên

Mẫu mới dùng “cùng bài kệ” khi cả hai gợi ý mô tả kệ, “cùng mục” khi cả hai mô tả mục trong sách, và “cùng nguồn” với các cặp khác loại. Hai câu trong mỗi cặp dùng chung lời hỏi và thứ tự A/B. Lượt chấm lại giữ nguyên gợi ý, đoạn chủ đề, nhãn, bằng chứng và checkpoint.

Pipeline Qwen cho cùng dự đoán ở cả 20 câu, với 0/20 khớp nhãn chính xác và 18 câu từ chối. Câu về kệ Duy Ngạn vẫn trả bản dịch hợp lệ ở trang 80. Bước tìm đoạn của pipeline chấm riêng hai gợi ý, còn bộ trích cạnh đọc corpus. Với đối chứng Qwen được cấp sẵn ứng viên và đọc cả câu hỏi, kết quả đúng phương án và trang vẫn là 10/20, dù hai dự đoán đã đổi. Đồ thị tự trích vẫn đủ hai cạnh nguồn ở 2/20 câu.

### Lập chỉ mục theo phạm vi in trên PDF

Chỉ mục cũ nhận được nguồn cho 249 bản ghi. Khi đoạn thuộc một mục, bài kệ hoặc truyện chưa được lập chỉ mục, bộ duyệt không có cạnh để đến đoạn đó. Chế độ `layout` căn văn bản của bản ghi vào dòng in và xác nhận tiêu đề mục bằng lớp chữ PDF. Mục kéo dài đến tiêu đề kế tiếp, kể cả qua trang. Bài kệ và bản dịch được nhóm theo dấu dẫn và bố cục dòng in. Với truyện, lời ghi người thuật áp dụng trong mục chứa nó và kết thúc ở chính dòng ghi nguồn. Trích dẫn rõ nguồn trong chỉ mục cũ được ưu tiên hơn phạm vi bao quanh. [Mã lập chỉ mục](../scripts/long_thu_layout.py)

TF–IDF lấy ứng viên trên toàn sách và trong nguồn đã nhận diện từ đoạn chủ đề. Qwen dùng ngữ cảnh để chọn cặp ứng viên, rồi chấm nội dung bản ghi trong cùng nguồn và trang. Đồ thị trả trang và đường dẫn cùng tiêu đề hoặc bản ghi làm căn cứ gán nguồn. [Mã tìm đoạn](../scripts/long_thu_transfer.py)

Lượt chấm lại giữ nguyên checkpoint và các nhãn. Điểm đường dẫn yêu cầu khớp phương án, trang và bản ghi. Với nguồn mới có tên do hệ thống đặt theo tiêu đề hoặc câu mở đầu, nút nguồn được đối chiếu bằng đúng tiêu đề in và trang, hoặc bằng bản ghi chứa lời dẫn hay lời ghi người thuật. Các trường này đã có trong chú giải trước lượt chạy. `literal_answer_and_path` lưu riêng kết quả khi so nguyên chuỗi tên nút. Phép đối chiếu dấu in chỉ dùng để tính điểm.

| Cấu hình trên 20 câu | Đúng phương án | Đúng phương án và trang | Khớp toàn đường dẫn | Từ chối |
| --- | ---: | ---: | ---: | ---: |
| Chỉ mục cũ, cách hỏi tự nhiên | 2/20 | 0/20 | 0/20 | 18 |
| Chỉ mục theo PDF và xếp hạng ngữ cảnh | 20/20 | 18/20 | 11/20 | 0 |
| Thêm chọn bản ghi trên trang dự đoán | 20/20 | 18/20 | **14/20** | 0 |

Chỉ mục theo PDF gắn nguồn cho 3.137 bản ghi, gồm 249 gán nguồn cũ được giữ nguyên. Khi cấp đúng đoạn, đồ thị tự trích có đủ cạnh ở 20/20 câu so với 2/20 trước đó. Qwen khớp 7/10 đường dẫn phải nối qua trang. Một trong sáu sai khác còn lại là bản dịch hợp lệ của kệ Duy Ngạn ở trang 80. Các lỗi khác gồm chọn dòng dẫn thay vì vế kệ và chọn đoạn cùng mục ở trang 102 thay vì lời nguyện tiếp theo ở trang 103. Điểm sau sửa đo trên tập đã dùng để phân tích lỗi.

Trên bộ 16 câu trước, cấu hình `layout` giữ mức 16/16. Trên bộ 14 câu về cấu trúc tài liệu, điểm khớp giảm từ 14/14 xuống 12/14, dù cả 14 trang vẫn đúng. Hai lỗi nằm ở cấp bản ghi trong lời bạt trang 149 và bài kệ trang 75. Cấu hình đối chứng của hai bộ trước vẫn có thể chạy lại.

### Kiểm tra bằng chứng tại bản ghi

Lượt kiểm tra kế tiếp dùng cùng đồ thị và ứng viên. Với kệ có phần dịch được đánh dấu và có số dòng khớp, bộ xếp hạng đọc vế gốc kèm đúng dòng dịch tương ứng. Vai trò của bản ghi được lấy từ vị trí in, gồm dòng mở đầu, vế kệ, bản dịch và lời dẫn. Với văn xuôi, bước đối chiếu chỉ nối phần tiếp của câu đang dang dở nếu các bản ghi nằm cùng đoạn in, cùng nguồn và cùng trang. Với các lời nhận xét cùng nhắc một quyển sách, hệ thống so nội dung cả đoạn in sau khi quy các cách gọi tên sách về một cách gọi chung.

Lượt xác minh giữ nguồn đã chọn. Đổi bản ghi trên cùng trang cần chênh lệch log-odds ít nhất 0,5. Đổi trang cần vượt mốc lớn hơn giữa 0 và điểm ứng viên tốt nhất ở trang cũ ít nhất 2 log-odds. Khi hai bản ghi dùng phần nối của nhau, ứng viên mới phải xếp cao hơn khi chấm riêng nội dung từng bản ghi. [Mã căn chỉnh bằng chứng](../scripts/long_thu_evidence.py) · [Kiểm thử ranh giới và nguồn](../tests/test_long_thu_layout.py)

Trên mẫu 20 câu, lượt mới giữ đủ 14 đường dẫn đã đúng và sửa `long-thu-unseen-03-B`. Hệ thống chọn vế “Quan Âm trợ viễn thiếp” ở trang 79 nhờ đối chiếu lời dịch dòng tương ứng. Điểm khớp bản ghi và đường dẫn tăng lên 15/20, trong khi điểm trang giữ ở 18/20 và cả 20 câu đều có đáp án. Bản ghi chuẩn nằm trong năm ứng viên của nguồn được chọn ở 20/20 câu. Câu 04-A vẫn dẫn bản dịch hợp lệ ở trang 80. Chấm riêng với bằng chứng tương đương đó đạt 16/20. Điểm 15/20 dùng đúng nhãn đã khóa.

Bộ 14 câu tăng từ 12/14 lên 14/14 khi chạy lại cùng chế độ `layout`. Hai đường dẫn được khôi phục là vế kệ của Hoài Ngọc ở trang 75 và lời bạt của Lưu Chương ở trang 149. Bộ 16 câu giữ 16/16. Lượt chạy giữ nguyên checkpoint và toàn bộ câu hỏi, nhãn và bằng chứng. Trên mẫu 20 câu vẫn còn lỗi chọn câu gần nghĩa và chọn trang 102 cho lời nguyện nằm ở trang 103.

Trên bộ 12 câu cũ, `layout` có đủ hai cạnh nguồn ở cả 12 câu và trả đúng phương án và trang ở 11/12. Điểm khớp đường dẫn là 8/12 cả trước và sau bước xác minh. Cấu hình `scoped` đã được điều chỉnh trước đây cho bộ này đạt 12/12 và vẫn là mặc định của bộ 12 câu. Phần kiểm toán nguồn dùng bộ trích tên nguồn trong `document-structure` và giữ kết quả 8/8 trường hợp có nguồn, 7/7 trường hợp cần để trống.

### Kiểm tra từng vế gợi ý và tập 32 câu

Với gợi ý có ít nhất hai vế đủ dài, Qwen chấm mức hỗ trợ của từng vế trên danh sách tối đa năm bản ghi đã xác minh. Điểm thấp nhất quyết định một đoạn có hỗ trợ đủ các vế hay không. Hệ thống chỉ thay bản ghi khi ứng viên đang chọn thiếu ít nhất một vế và một đoạn cùng trang hỗ trợ đủ. Nếu ứng viên dùng bản ghi đang chọn làm phần nối câu, phần chữ riêng của ứng viên phải hỗ trợ các vế còn thiếu. Cách này giữ nguyên nguồn và trang khi kiểm tra chính xác phần bằng chứng. [Mã xác minh](../scripts/long_thu_evidence.py)

Tập mới có 32 câu theo 16 cặp A/B, từ 23 trang và 16 nguồn chưa được chú giải ở các bộ trước. Có 24 câu cần nối qua trang. Mẫu tập trung vào mục văn xuôi có tiêu đề, kèm một bài kệ và một truyện ghi người thuật. Các đoạn, tiêu đề và dấu gán nguồn được đối chiếu trên PDF. Đoạn có nhãn và dấu gán nguồn tách theo mã bản ghi và trang khỏi toàn bộ chú giải trước, kể cả bộ kiểm toán. Toàn bộ sách vẫn nằm trong chỉ mục khi suy luận. Một đối chứng được cấp sẵn trang của hai ứng viên, rồi luôn chọn ứng viên cùng trang với đoạn chủ đề nếu chỉ có một, đúng 8, sai 6 và từ chối 18 câu. [Chú giải 32 câu](../data/long-thu-broad.tsv) · [Manifest](../data/long-thu-broad-lock.json)

| Lượt đầu trên 32 câu | Đúng phương án và trang | Khớp bản ghi và đường dẫn |
| --- | ---: | ---: |
| TF–IDF có ngữ cảnh và đồ thị | 30/32 | 6/32 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 32/32 | 13/32 |
| Qwen xác minh bản ghi theo cấu trúc in | 32/32 | **29/32** |
| Thêm kiểm tra từng vế gợi ý | 32/32 | **29/32** |
| Cấp đúng mã ứng viên, dùng đồ thị tự trích | 32/32 | 32/32 |

Các phương án dùng cùng checkpoint và chỉ mục. Lượt đầu chạy từ commit `e02f585`, được khóa trước khi xem dự đoán trên tập 32 câu. Pipeline Qwen khớp đường dẫn ở 21/24 câu khác trang và 8/8 câu cùng trang, toàn bộ 32 câu đều có bản ghi đúng trong năm ứng viên. Ba câu sai ở cấp bản ghi vẫn trỏ đúng trang. Đối chứng Qwen chỉ chọn A/B từ hai đoạn đã liên kết đúng phương án và trang ở 18/32 câu khi thấy đoạn chủ đề và 16/32 khi ẩn.

Ba lỗi là chọn tiền đề thay cho câu chất vấn ở trang 29, chọn một mẩu câu tiếp nối thay cho đoạn ví dụ về gỗ ở trang 30 và chọn lời dẫn về người xuất gia thay cho lời cảnh tỉnh ở trang 93. Phép chấm đường dẫn đối chiếu tiêu đề và trang in, hoặc mã bản ghi của lời dẫn hay lời ghi người thuật. Tên nút do hệ thống đặt có thể khác chuỗi tên trong chú giải. `literal_answer_and_path` lưu riêng phép so chuỗi tên.

Chấm lại trên bộ 20 câu, phiên bản kiểm tra từng vế ban đầu sửa được câu về cá nhỏ nhưng chọn nhầm bản ghi đứng trước ở câu về người chữa bệnh. Phiên bản cuối yêu cầu mỗi vế có điểm hỗ trợ ít nhất bằng bản ghi đang chọn, đồng thời tất cả vế đều đạt điểm dương. Điều kiện này giữ đáp án đúng của câu về người chữa bệnh và sửa câu về cá nhỏ ở trang 102. Điểm đường dẫn tăng từ 15/20 lên 16/20, trong đó nhóm khác trang tăng từ 7/10 lên 8/10. Điểm trang giữ ở 18/20. Hai bộ hồi quy giữ mức 14/14 và 16/16. Toàn bộ dự đoán và chỉ số trên bộ 32 câu trùng với lượt đầu.

### Phân biệt bản ghi chứa bằng chứng và đoạn dẫn

Khi một câu in được chia thành nhiều bản ghi, đoạn dẫn và phần tiếp theo có thể cùng khớp một gợi ý nếu được chấm với ngữ cảnh chung. Bước xác minh mới chấm riêng phần chữ của mỗi ứng viên và chấm lại ứng viên được đánh dấu trong đoạn in. Một phép so sánh bổ sung giữ phần văn bản đứng trước, rồi che ứng viên để đo mức hỗ trợ do riêng ứng viên đóng góp. Hệ thống đổi bản ghi trong danh sách tối đa năm ứng viên cùng nguồn và trang khi phần chữ riêng có điểm dương và ít nhất một phép kiểm tra cho mức tăng vượt 2 điểm logit. [Mã xác minh](../scripts/long_thu_evidence.py)

Trên bộ 32 câu, số đường dẫn khớp tăng từ 29 lên 32, gồm mức tăng từ 21/24 lên 24/24 ở các câu nối qua trang. Cả hai cấu hình đều chọn đúng phương án và trang ở 32/32 câu. Bước mới chọn đúng câu chất vấn ở trang 29, ví dụ về danh mộc ở trang 30 và lời cảnh tỉnh ở trang 93. Đây là lượt chấm lại sau khi phân tích ba lỗi trên cùng bộ câu hỏi. Kết quả giữ lại để đo tổng quát hóa trước phân tích lỗi là 29/32.

Các lượt kiểm tra hồi quy dùng cấu hình `layout`, cùng checkpoint và chú giải.

| Tập Long Thư | Khớp đường dẫn trước | Khớp đường dẫn sau | Đúng phương án và trang sau |
| --- | ---: | ---: | ---: |
| Bộ 20 câu | 16/20 | 16/20 | 18/20 |
| Bộ 14 câu | 14/14 | 14/14 | 14/14 |
| Bộ 16 câu | 16/16 | 16/16 | 16/16 |
| Bộ 12 câu kèm kiểm toán nguồn | 8/12 | 8/12 | 11/12 |

Cấu hình `scoped` đã công bố ở phần kiểm tra đoạn mở đầu đạt 12/12 trên bộ 12 câu. Kết quả đối chứng TF–IDF trên 32 câu trùng với lượt trước.

### Đối chiếu bằng chứng qua trang trên bộ 20 câu

Hai đoạn đúng đã có trong danh sách năm ứng viên. Khi gợi ý hỏi một câu kệ, pipeline đối chiếu bản dịch với các dòng đã căn hàng theo bố cục in và trả về trang nguyên văn nếu ghép được duy nhất một bản ghi. Gợi ý yêu cầu bản dịch vẫn dùng trang của bản dịch. Với gợi ý mô tả một sự việc tiếp theo, Qwen chấm thứ tự bằng văn bản đứng trước trong cùng nguồn, rồi chấm riêng chi tiết cần có trong bản ghi đích. So sánh với phiên bản che bản ghi giúp kiểm tra mức hỗ trợ do bản ghi đóng góp. Bước này chỉ xét trang liền kề đã có trong danh sách ứng viên cùng nguồn. [Mã xác minh](../scripts/long_thu_evidence.py)

| Câu | Trang trước | Trang sau | Bằng chứng đã chọn |
| --- | ---: | ---: | --- |
| `long-thu-unseen-04-A` | 80 | 79 | Vế nguyên văn của kệ Duy Ngạn về bàn tay từ bi |
| `long-thu-unseen-08-B` | 102 | 103 | Lời nguyện độ những sinh mạng đã sát hại trong mục Khuyến ngư giả |

Lượt chấm lại đúng phương án và trang ở 20/20 câu, tăng từ 18/20. Điểm khớp đường dẫn tăng từ 16/20 lên 18/20, gồm 9/10 câu nối qua trang. Hai câu còn lệch bản ghi cùng trang là `long-thu-unseen-01-B` (97) và `long-thu-unseen-06-A` (53). Lượt chạy dùng cùng checkpoint, câu hỏi và nhãn đã khóa, sau khi phân tích lỗi trên chính bộ 20 câu. [Chú giải](../data/long-thu-unseen.tsv)

Các dự đoán trên bốn bộ hồi quy trùng với cấu hình xác minh bản ghi. Điểm khớp đường dẫn lần lượt là 32/32, 14/14, 16/16 và 8/12. Kết quả kiểm toán nguồn trên bộ 12 câu cũng trùng với lượt trước.

### Phân biệt các bản ghi gần nghĩa

Trên bộ 20 câu, bước mới đối chiếu hai vế trong cùng bài kệ theo cả hai thứ tự, với gợi ý đầy đủ và với phần mệnh đề. Với phép ví, Qwen chấm cả nội dung cụ thể và việc bản ghi có nối được hai vế của phép so sánh. Cả hai kiểm tra chỉ xét bản ghi cùng nguồn và trang. Bước này sửa `long-thu-unseen-01-B` về người đang khỏe mạnh ở trang 97 và `long-thu-unseen-06-A` về lời giải phép ví ở trang 53. Kết quả chấm lại sau phân tích lỗi đạt **20/20 phương án và trang, 20/20 đường dẫn**, trong đó 10/10 câu nối qua trang. [Mã xác minh](../scripts/long_thu_evidence.py)

Lượt kiểm tra hồi quy trên bộ 32 câu giữ đủ 32/32 đường dẫn với cùng dự đoán. Bộ kiểm thử mã đạt 15/15.

### Đánh giá trên bộ 50 câu

Bộ mới dùng 25 cặp A/B từ 15 mục văn xuôi. Có 18 trang chứa bản ghi đích và một trang chỉ chứa tiêu đề. Có 10 câu nối qua trang. Bằng chứng được kiểm tra theo PDF và đối chiếu với các bộ trước theo mã bản ghi, trích đoạn và đoạn in. Một số trang PDF xuất hiện ở các bộ trước nhưng được dùng với các đoạn in khác, nên kết quả được thống kê riêng cho hai nhóm. Toàn bộ sách có sẵn trong chỉ mục. [Chú giải](../data/long-thu-extended-50.tsv) · [Manifest](../data/long-thu-extended-50-lock.json)

Pipeline và chú giải được khóa tại commit `22edf96` trước lượt chấm đầu. Qwen dùng cùng checkpoint với bộ 20 câu.

| Cấu hình trên bộ 50 câu | Đúng phương án và trang | Khớp toàn đường dẫn |
| --- | ---: | ---: |
| TF–IDF theo bản ghi | 43/50 | 32/50 |
| TF–IDF có ngữ cảnh | 44/50 | 9/50 |
| Qwen và xác minh bằng chứng | **48/50** | **46/50** |
| Cấp đúng mã ứng viên, dùng cạnh tự trích | 50/50 | 50/50 |

Qwen chọn đúng phương án ở 49/50 câu, có đúng bản ghi trong năm ứng viên ở 47/50 câu và trả lời cả 50 câu. Bước phân biệt bản ghi giữ nguyên dự đoán trên bộ này. Nhóm 10 câu nối qua trang đạt 9/10 trang và 8/10 đường dẫn. Nhóm 40 câu cùng trang đạt 39/40 trang và 38/40 đường dẫn. Trong nhóm 35 câu có cả ba bản ghi ở trang chưa chú giải, Qwen khớp 33/35 đường dẫn. Nhóm có ít nhất một trang đã chú giải đạt 13/15. Đối chứng được cấp sẵn trang ứng viên chọn đúng 40 câu cùng trang và từ chối 10 câu.

| Câu lệch đường dẫn | Quan sát |
| --- | --- |
| 17-B | Chọn lời bình gần nghĩa ở trang 115. Bản ghi chuẩn ở trang 114 nằm thứ ba. |
| 19-B | Gán nhầm gợi ý về sát sinh cho một mục khác nên chọn sai phương án. |
| 22-A | Đúng trang 106 nhưng chọn lời tự xét về nghề thay cho lời sám hối sau đó. |
| 22-B | Đúng trang 131 nhưng chọn một vế trong bản dịch lời cổ thay cho bản ghi chứa nguyên văn. |

Ba câu cuối thiếu bản ghi chuẩn trong năm ứng viên cuối. Đồ thị có đủ cạnh kiểm chứng cho cả 50 câu khi được cấp bản ghi đúng. Kết quả giữ theo nhãn đã khóa, kể cả khi một đoạn khác mang ý gần nghĩa.

### Truy xuất lại theo loại lời dẫn

Trong hai câu về sám hối và lời cổ, bản ghi chuẩn từng có trong danh sách xếp hạng bản ghi chính xác. Cửa sổ ngữ cảnh và bước xác minh chung lại ưu tiên đoạn bàn cùng chủ đề, khiến bản ghi chuẩn rơi khỏi danh sách cuối. Bước mới đọc loại lời nói trong gợi ý và tìm lại bản ghi có dấu hiệu phù hợp trong cùng mục và trang. Qwen kiểm tra cả nội dung riêng của bản ghi lẫn bản ghi được đánh dấu cùng ngữ cảnh. Dấu hiệu xuất hiện trong một vế mở đầu chưa kết thúc cũng được xét khi văn bản bị tách thành nhiều bản ghi. [Mã xác minh](../scripts/long_thu_evidence.py)

Chấm lại bộ 50 câu với cùng Qwen3-Reranker-0.6B, số đường dẫn đúng tăng từ 46 lên 48 và số bản ghi chuẩn trong năm ứng viên tăng từ 47 lên 49. Hệ thống giữ đủ 46 câu đã đúng và sửa 22-A và 22-B. Điểm phương án và trang giữ ở 48/50. Hai lỗi còn lại là chọn lời bình gần nghĩa ở trang 115 và gán đoạn nói về sát sinh cho nhầm mục.

Hai bộ hồi quy 20 và 32 câu giữ nguyên mọi dự đoán, với 20/20 và 32/32 đường dẫn. Bộ kiểm thử mã đạt 16/16.

### Đánh giá trên bộ 64 câu

Bộ mới có 32 cặp đối chứng A/B từ 35 trang và 25 đơn vị nguồn, trong đó 16 nguồn chưa có trong chú giải trước. Có 20 câu văn xuôi, 20 câu chuyện, 12 câu trích dẫn hay dẫn chiếu và 12 câu về kệ. Có 31 câu nối qua trang và 33 câu cùng trang. Các bản ghi chủ đề và đáp án cùng đoạn in chứa trích đoạn tách khỏi chú giải trước. Có ba trang hoàn toàn mới và mỗi câu có ít nhất một đoạn ở trang đã chú giải. Năm dấu ghi nguồn được dùng lại để nhận diện những đơn vị nguồn đã biết. [Chú giải](../data/long-thu-diverse-64.tsv) · [Manifest](../data/long-thu-diverse-64-lock.json)

Mã chạy và chú giải được khóa tại commit `a450102` trước lượt chấm đầu. Mỗi cặp trình bày cùng hai gợi ý nhưng đổi đoạn chủ đề, sao cho một câu có đáp án A và câu kia có đáp án B. Ba cạnh bằng chứng nối đoạn chủ đề với nguồn, bản ghi đích và trang PDF.

| Cấu hình | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: |
| TF–IDF theo bản ghi | 55/64 | 47/64 |
| TF–IDF có ngữ cảnh | 58/64 | 24/64 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 60/64 | 45/64 |
| Qwen xác minh bản ghi | **60/64** | **57/64** |
| Cấp đúng mã ứng viên, dùng cạnh tự trích | 64/64 | 64/64 |

Điểm đường dẫn là 17/20 ở văn xuôi, 19/20 ở truyện, 11/12 ở trích dẫn và 10/12 ở kệ. Nhóm nối qua trang khớp 28/31 đường dẫn và nhóm cùng trang khớp 29/33. Đối chứng được cấp sẵn trang ứng viên trả đúng 33 câu cùng trang và từ chối cả 31 câu nối qua trang. Bước truy xuất lại theo loại lời dẫn giữ nguyên dự đoán trên bộ 64 câu. Mức tăng hai đường dẫn của riêng bước này được đo ở lượt chấm lại bộ 50 câu.

Qwen có bản ghi chuẩn trong năm ứng viên cuối ở 61/64 câu. Bốn lỗi còn bản ghi chuẩn trong danh sách gồm chọn nhầm trang, nhầm vế kệ hoặc nhầm lời dẫn thành nội dung kệ. Chẳng hạn, câu 13-B hỏi vế kệ nhắc niệm A Di Đà sau khi nói đến tu phước và huệ. Hệ thống đặt đúng trang 136 nhưng chọn bản ghi mở đầu của bài. Khi cấp đúng mã bản ghi, đồ thị đủ cạnh cho cả 64 câu.

**Ví dụ từ dự đoán `long-thu-diverse-64-12-A`.** Đầu vào là đoạn “Xem như trong truyện ông Phòng Chữ…” ở trang 56. Câu hỏi yêu cầu chọn đoạn có cùng nguồn và trả trang PDF.

- A. Cảnh người bất tỉnh, hồn xuống âm phủ gặp người cai quản cõi chết.
- B. Cảnh vừa niệm Phật một tiếng thì ốc sò hóa thành chim bay đi.

Hệ thống trả **A, trang 80**. Đoạn dẫn ở trang 56 cho biết nguồn là *truyện ông Phòng Chữ*. Cạnh trích dẫn nối nguồn này với bản ghi mở đầu “Ông Phòng Chữ chết giấc, hồn xuống dưới Âm phủ ra mắt vua Diêm La”, và cạnh cuối trả vị trí PDF. Gợi ý B thuộc mục *Thiệu An Phủ niệm Phật thoát nạn* ở trang 122.

### Đọc phần đứng trước bản ghi

Các gợi ý về vế kệ, lời dẫn chiếu đến một nhóm đã nêu và hai đoạn ở trang liền kề cần phân biệt nội dung mà từng bản ghi thực sự phát biểu. Bước mới chấm riêng bản ghi được đánh dấu với tối đa bốn bản ghi đứng trước trong cùng nguồn. Bản sao dùng làm đối chứng che bản ghi đích và giữ phần đứng trước. Hệ thống so điểm có và không có bản ghi để kiểm tra mệnh đề mà bản ghi đóng góp, rồi chỉ thay đoạn khi được mô hình xác nhận đủ mạnh. [Mã xác minh](../scripts/long_thu_evidence.py)

Chấm lại bộ 64 câu với cùng checkpoint, điểm đường dẫn tăng từ 57/64 lên 61/64, và điểm phương án và trang từ 60/64 lên 61/64. Ba bản ghi được sửa ở cùng trang và một câu chuyển đáp án từ trang 92 sang 91. Trong ví dụ về Kinh Kim Cang, các dòng trước giải thích “ba tâm này” là quá khứ, hiện tại và vị lai. Bản ghi đích là câu xếp cả ba vào vọng tưởng. Hai vế kệ được sửa gồm câu nhắc niệm A Di Đà sau lời nói về phước và huệ, và câu nêu người mua và người giết cùng mang nghiệp. Cả bốn bản ghi chuẩn đều đã có trong năm ứng viên. Ba lỗi còn lại thiếu bản ghi chuẩn trong danh sách này.

Chạy lại bước xác minh mới trên các danh sách ứng viên đã lưu của ba bộ cũ giữ nguyên kết quả 20/20, 32/32 và 48/50 đường dẫn.

### Bộ 32 câu qua ranh giới trang

Bộ mới gồm 16 cặp A/B từ 16 nguồn trên 22 trang của cùng ấn bản. Có 24 câu cần nối qua trang. Trong số đó, 12 câu có phương án nhiễu nằm ngay trên trang của đoạn chủ đề. Bản ghi chủ đề, bản ghi đích và các đoạn in chứa trích đoạn tách khỏi các chú giải trước. Có thể dùng lại trang PDF hoặc dấu ghi nguồn. Mỗi câu giữ yêu cầu trả đúng phương án, trang và cả ba cạnh bằng chứng. [Chú giải](../data/long-thu-boundary-32.tsv) · [Manifest](../data/long-thu-boundary-32-lock.json)

Pipeline và chú giải được khóa tại commit `6a38af3` trước lượt đầu. Đối chứng chỉ được cấp trang của hai ứng viên và chọn ứng viên cùng trang với đoạn chủ đề trả đúng 8 câu, trả sai 12 câu và từ chối 12 câu. Bộ kiểm thử mã đạt 18/18.

| Cấu hình trên bộ 32 câu mới | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: |
| TF–IDF theo bản ghi | 29/32 | 23/32 |
| TF–IDF có ngữ cảnh | 32/32 | 9/32 |
| Qwen trước bước kiểm tra phần đứng trước | 32/32 | 30/32 |
| Qwen có bước kiểm tra phần đứng trước | **32/32** | **30/32** |
| Cấp đúng mã ứng viên, dùng cạnh tự trích | 32/32 | 32/32 |

Pipeline khớp 22/24 đường dẫn nối qua trang và 8/8 đường dẫn cùng trang. Nhóm 12 câu có phương án nhiễu trên trang chủ đề đạt 12/12 phương án và trang, với 11/12 đường dẫn. Bước mới giữ nguyên dự đoán của cấu hình trước trên bộ này. Mức tăng bốn đường dẫn do bước mới được đo khi chấm lại bộ 64 câu.

Hai lỗi đều ở cặp 11. Câu 11-A chọn lời dẫn của Lão Tử ở trang 136 thay cho vế sau nêu lòng từ đứng đầu. Bản ghi chuẩn vẫn nằm trong năm ứng viên. Câu 11-B chọn câu nói về tu phước riêng ở trang 135 trong khi gợi ý hỏi kết quả của việc tu phước và tu huệ. Bản ghi chuẩn vắng mặt trong năm ứng viên.

### Chọn bản ghi trả lời đủ ý

Với lời giải có câu in tách thành nhiều bản ghi, pipeline đối chiếu phần chi tiết trong gợi ý với lời dẫn và vế tiếp theo. Qwen chấm hai thứ tự của cặp bản ghi, rồi kiểm tra vế tiếp theo cùng phần đứng trước và dưới điều kiện che vế đó. Với gợi ý phân biệt hoặc so sánh, pipeline xét tối đa tám ứng viên theo điểm TF–IDF trong cùng nguồn và trang. Qwen chấm riêng mức khớp nội dung và mức đầy đủ của hai vế so sánh. [Mã chọn bản ghi](../scripts/long_thu_transfer.py) · [Mã xác minh](../scripts/long_thu_evidence.py)

Lượt chấm lại bộ 32 câu qua ranh giới trang dùng cùng checkpoint và nhãn đã khóa. Số đường dẫn đúng tăng từ 30/32 lên 32/32. Cả 24 câu nối qua trang và 12 câu có phương án nhiễu trên trang chủ đề đều khớp đường dẫn. Hai bản ghi được sửa gồm vế nói lòng từ đứng đầu trong ba ngôi báu ở trang 136, và câu “Tu phước được giàu sang, tu huệ được sáng ngỏ” ở trang 135. Bản ghi trang 135 đứng thứ sáu theo điểm TF–IDF trong nguồn và trang đã chọn, và trở lại nhóm ứng viên ở bước mới. Mốc 30/32 vẫn là điểm lượt đầu của bộ này trước phân tích lỗi.

Kiểm tra hồi quy bước mới trên các dự đoán đã lưu giữ các mức 61/64, 48/50, 32/32 và 20/20 đường dẫn. Toàn bộ 20 kiểm thử mã đều đạt.

### Bộ 32 câu với ứng viên từ hai mục liền kề

Bộ mới ghép 16 cặp gợi ý thuộc tám nhóm mục liền kề trong Long Thư. Tất cả 32 câu buộc nối qua trang, với 16 đáp án A và 16 đáp án B. Các cặp lấy hai đoạn có chủ đề chung, chẳng hạn hai cách giải thích phước thọ hoặc hai cảnh trước khi một vị sư qua đời. Trong 16 câu, phương án nhiễu nằm ngay trên trang chủ đề. Đối chứng được cấp sẵn trang của hai ứng viên trả sai cả 16 câu này và từ chối 16 câu còn lại.

Các bản ghi và đoạn in chứa trích đoạn tách khỏi những bộ cũ. Bộ mới dùng cùng ấn bản, có dùng lại trang PDF và tiêu đề nguồn. Pipeline giữ ở commit `8df31b3`. Chú giải và mã chạy đánh giá được khóa tại `8b65311` trước lượt đầu. Mã chạy kiểm tra hash của corpus, PDF, lớp chữ, checkpoint Qwen và chú giải trước khi chấm. [Chú giải 32 câu](../data/long-thu-matched-32.tsv) · [Manifest](../data/long-thu-matched-32-lock.json)

Tập gồm 16 đơn vị nguồn trên 24 trang PDF, trong đó trang 78 và 129 chưa được dùng làm trang bằng chứng ở các bộ cũ. Đây là mẫu có chủ đích để thử gán đoạn vào đúng mục khi chủ đề dễ lẫn.

| Cấu hình | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: |
| TF–IDF theo bản ghi | 29/32 | 25/32 |
| TF–IDF có ngữ cảnh | 29/32 | 2/32 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 30/32 | 15/32 |
| Pipeline đã khóa | **30/32** | **28/32** |
| Đồ thị tự trích, cấp đúng mã ứng viên | 32/32 | 32/32 |

Pipeline khớp 13/16 đường dẫn ở nhóm có ứng viên nhiễu cùng trang với chủ đề và 15/16 ở nhóm còn lại. Hai câu trong mỗi cặp đều khớp đường dẫn ở 12/16 cặp. Bản ghi chuẩn có mặt trong năm ứng viên cuối ở 30/32 câu. Bước kiểm tra mệnh đề đầy đủ cho cùng dự đoán với bước ngay trước trên mẫu này.

| Câu | Lỗi theo nhãn đã khóa | Bản ghi chuẩn trong năm ứng viên |
| --- | --- | --- |
| 01-B | Chọn A thay cho B. Câu hỏi tìm lời khuyên tránh sát sinh để sống lâu. Hệ thống ra đúng số 127 nhưng liên kết với nhận xét về thời điểm hưởng phước. | Vắng |
| 03-A | Đúng trang 23 nhưng chọn vế nói cõi này lúc vui lúc buồn. Gợi ý hỏi vế tiếp theo nói niềm vui ở cõi kia kéo dài mãi. | Có |
| 07-A | Đúng trang 54 nhưng chọn lời đáp sau đó. Cả hai đoạn đều nói sẽ trở lại độ người thân và người oán sau khi đắc đạo. | Có |
| 13-A | Chọn B, trang 95, thay cho A, trang 94. Gợi ý đúng dùng việc cấy lúa năm trước để ví phước hiện đời. | Vắng |

Hai lỗi chọn nhầm phương án xuất hiện ngay ở bước gán ứng viên vào mục. Hai lỗi còn lại xảy ra ở bước chọn bản ghi. Câu 07-A cho thấy phép đo khớp bản ghi cũng tính sai khi một đoạn khác ở đúng trang diễn đạt gần như cùng ý. Điểm lượt đầu giữ theo chú giải đã khóa.

#### Chấm lại sau khi mở rộng tìm ứng viên

Hai bản ghi đúng của 01-B và 13-A đã có trong tập được Qwen chấm. Chúng rơi khỏi các bước sau khi hệ thống cố định mục cho mỗi phương án. Với 01-B, đoạn nói về tuổi thọ ở trang 20 kể một phản ví dụ, còn lời khuyên trong mục chủ đề ở trang 127 dùng lối nói “đừng sát sanh”. Với 13-A, trang 127 cũng dùng phép ví cấy lúa và hưởng phước tương tự trang 94, nên khớp chủ đề riêng từng gợi ý dễ kéo ứng viên sang một mục xa.

Khi cấu hình cũ gán một phương án cho mục ngoài các mục liền kề, bước mới thử cách gán ngược lại. Nó tìm một bản ghi trong mục chủ đề và một bản ghi trong mục liền kề, rồi dùng Qwen đối chiếu mỗi gợi ý với phần tiếng Việt và nguyên văn Hán nếu có. Khi bản ghi đứng sau một câu chưa kết thúc trong cùng mục, hệ thống chấm thêm phiên bản có vế trước để giải tham chiếu. Hệ thống chỉ đổi cách gán nếu bằng chứng cho cả hai gợi ý mạnh hơn. Điểm được tính trên cùng chú giải, PDF, corpus và checkpoint của lượt đầu.

| Cấu hình trên cùng 32 câu | Đúng phương án và trang | Khớp đường dẫn | Bản ghi chuẩn trong top 5 |
| --- | ---: | ---: | ---: |
| Pipeline lúc khóa | 30/32 | 28/32 | 30/32 |
| Tìm lại ứng viên trong các mục liền kề | **32/32** | **30/32** | **32/32** |

Câu 01-B đổi từ A sang B với bản ghi “muốn được trường thọ thì phải cần đừng sát sanh” ở trang 127. Câu 13-A đổi từ B, trang 95, sang A, trang 94, với đúng vế nói về giống mạ cấy năm ngoái. Hai câu này là hai dự đoán duy nhất thay đổi. Câu 03-A và 07-A vẫn đúng phương án, đúng trang và lệch bản ghi đã chú giải. Đây là điểm chấm lại sau khi phân tích bộ 32 câu, còn điểm lượt đầu vẫn là 28/32 đường dẫn.

Trên bộ 32 câu qua ranh giới trang trước đó, chạy lại toàn bộ pipeline với cùng checkpoint cho 32/32 phương án, trang và đường dẫn. Cả 32 dự đoán và các bản ghi được gán cho hai phương án trùng với cấu hình trước bước tìm lại. Lượt kiểm tra này lưu tại `runs/long-thu-boundary-32-layout-candidate-recovery-natural/`.

#### Kiểm tra thứ tự và vai trò của bản ghi trong cùng trang

Với gợi ý có vế dẫn “sau khi nói…”, bước cuối chấm riêng phần nội dung cần tìm và phần bối cảnh. Hệ thống chuyển sang bản ghi liền sau khi bản ghi đó hỗ trợ nội dung chính tốt hơn, còn bản ghi trước hỗ trợ bối cảnh tốt hơn. Ở trang 23, câu về vui buồn ở cõi này tạo bối cảnh cho câu ngay sau về niềm vui kéo dài ở cõi kia.

Với gợi ý yêu cầu tìm lời nguyện, nếu bản ghi đang chọn mở đầu bằng dấu hiệu trả lời và cùng ý nguyện đã được nêu trước câu hỏi, hệ thống ưu tiên lần nêu trước khi Qwen xác nhận cả hai đoạn diễn đạt lời nguyện với mức hỗ trợ gần nhau. Ở trang 54, đoạn trong phần trình bày và đoạn trong lời đáp đều nói sẽ trở lại giúp người thân và người oán sau khi đắc đạo. Chú giải chọn đoạn trong phần trình bày.

Trên cùng bộ 32 câu và checkpoint, bước này nâng số đường dẫn khớp chú giải từ 30/32 lên **32/32**. Phương án và trang vẫn đúng ở cả 32 câu. Bản ghi đích đổi ở 03-A và 07-A. Cùng hai gợi ý đó xuất hiện dưới dạng phương án nhiễu ở 03-B và 07-B, nên các liên kết nhiễu cũng được cập nhật và đường dẫn trả lời giữ nguyên. Mốc lượt đầu của bộ vẫn là 28/32 đường dẫn.

### Bộ 36 câu với bản ghi nhiễu trên trang đáp án

Bộ mới gồm 18 cặp gợi ý, cân bằng 18 đáp án A và 18 đáp án B, trên 18 mục và 27 trang của cùng ấn bản. Sáu mục chưa có chú giải ở các bộ trước. Các bản ghi chuẩn và đoạn in chứa chúng tách khỏi các bộ trước. Cả 27 trang đã xuất hiện ở ít nhất một bộ cũ.

Cả 36 câu cần nối qua trang. Trong 18 câu, phương án sai nằm ngay trang chủ đề. Thêm vào đó, mỗi phương án đúng có một bản ghi nhiễu trên **trang đáp án**, với 35/36 bản ghi nhiễu thuộc cùng mục. Chú giải ghi chi tiết phân biệt chúng, chẳng hạn vế dẫn chỉ hỏi hình ảnh trời mưa, còn vế cần tìm giải hình ảnh đó là lúc mạng sống sắp hết. Các bản ghi nhiễu bổ sung dùng để phân tích đầu ra. Văn bản câu hỏi vẫn gồm hai gợi ý.

Mã suy luận của lượt đầu giữ ở commit `3fe56b3`. Bộ câu hỏi, bằng chứng và chú giải bản ghi nhiễu được khóa tại `e27e322` trước lần chạy Qwen. [Tập 36 câu](../data/long-thu-same-page-36.tsv) · [Manifest chạy lại](../data/long-thu-same-page-36-lock.json)

| Cấu hình | Đúng phương án | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: | ---: |
| TF–IDF theo bản ghi | 35/36 | 34/36 | 27/36 |
| TF–IDF có ngữ cảnh | 33/36 | 31/36 | 5/36 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 36/36 | 35/36 | 22/36 |
| Pipeline đã khóa | **36/36** | **34/36** | **27/36** |
| Đồ thị tự trích, cấp đúng mã ứng viên | 36/36 | 36/36 | 36/36 |

Pipeline khớp 13/18 đường dẫn ở nhóm có phương án sai nằm ngay trang chủ đề và 14/18 ở nhóm còn lại. Bản ghi chuẩn xuất hiện trong top 5 ở 33/36 câu. Bước kiểm tra thứ tự và vai trò cho cùng dự đoán với bước trước trên mẫu mới. Đối chứng dựa vào trang chủ đề sai 18 câu, từ chối 18 câu và đúng 0 câu. Đối chứng Qwen được cấp hai đoạn ứng viên chuẩn và ẩn đoạn chủ đề chọn đúng 18/36 phương án.

| Câu | Dự đoán và bằng chứng chuẩn |
| --- | --- |
| 03-B | Trang 29 thay cho trang 28. Lời hỏi–đáp ở trang 29 nhắc lại gần như cùng đối chiếu về một đời và nhiều kiếp. |
| 06-A | Trang 35 thay cho trang 34. Đoạn được chọn ví một hạt lúa cho nhiều hạt, còn gợi ý hỏi việc gieo một loại rồi thu loại khác. |
| 10-A | Trang 61. Chọn tên chú thay cho vế giải nghĩa tên chú. |
| 10-B | Trang 60. Chọn lời kể công đức và động tác lễ thay cho vế nêu bậc trung phẩm. |
| 11-A | Trang 73. Chọn hai cách đứng và đi thay cho vế bổ sung cách vừa lạy vừa niệm. |
| 15-A | Trang 128. Chọn lời dẫn liệt kê cơm áo và tài lộc thay cho vế nói chúng có định số. |
| 16-A | Trang 128. Chọn chỗ chung giữa hai đạo thay cho vế nói cả hai bỏ qua quả báo qua đời khác. |
| 17-A | Trang 133. Chọn quan hệ ham muốn làm hao huyết khí, ngược chiều với gợi ý. |
| 18-A | Trang 135. Chọn vế kể vị quan bỏ lấy của phi nghĩa thay cho vế nêu chức ông thực sự đạt được. |

Sáu dự đoán trúng chính bản ghi nhiễu đã chú giải trước. Bản ghi chuẩn vắng khỏi top 5 ở 03-B, 06-A và 15-A. Khâu chọn bản ghi trong mục là điểm nghẽn trên tập này. Điểm 27/36 là kết quả chạy lượt đầu với pipeline đã khóa.

#### Chấm lại sau khi xác minh bản ghi đích

Bước mới xét lại gợi ý tìm vế hoặc lời giải trong mục đã gán. Tập ứng viên ghép bản ghi lân cận theo thứ tự đọc với danh sách xếp hạng ban đầu và danh sách cuối. Cửa sổ có thể sang trang liền kề trong cùng mục. Qwen chấm nội dung chính của gợi ý và đối chiếu bản ghi khi có câu đứng trước. Khi điểm tăng nhờ ngữ cảnh, phép chấm lặp lại với bản ghi bị ẩn để kiểm tra phần bằng chứng mà bản ghi thực sự bổ sung. Các dấu hiệu giải nghĩa, trật tự trước–sau và ý phủ định được đối chiếu khi gợi ý yêu cầu.

| Chỉ số trên cùng 36 câu | Lượt đầu | Lượt chấm lại |
| --- | ---: | ---: |
| Đúng phương án | 36/36 | 36/36 |
| Đúng phương án và trang | 34/36 | **36/36** |
| Khớp đường dẫn | 27/36 | **36/36** |
| Bản ghi chuẩn trong top 5 | 33/36 | **36/36** |
| Số lần chọn bản ghi nhiễu đã chú giải | 6 | **0** |

Lượt chạy toàn bộ pipeline với cùng chú giải, corpus, PDF và checkpoint sửa đúng cả chín câu trong bảng lỗi. Hai câu lệch trang 03-B và 06-A trở về trang 28 và 34. Bảy câu còn lại chọn đúng bản ghi trên trang đã dự đoán. 27 câu vốn đúng giữ nguyên đầu ra. Phép kiểm tra riêng bước mới trên đầu ra đã lưu của bộ ghép mục liền kề giữ 32/32 đường dẫn. Điểm 36/36 của bộ mới là điểm chấm lại sau phân tích lỗi trên chính bộ đó.

### Bộ 72 câu kiểm tra khả năng tổng quát

Bộ mới gồm 36 cặp gợi ý, cân bằng 36 đáp án A và 36 đáp án B. Bằng chứng trải trên 54 trang PDF và 36 mục. Các đoạn chứa câu trả lời tách khỏi toàn bộ chú giải trước đó. Hai trang 42 và 62 được dùng làm trang đáp án lần đầu. Hai câu thuộc lời thuật ở trang 122 dùng lại dấu hiệu ghi người thuật và có đoạn bằng chứng mới.

Đối chiếu tiêu đề in cho thấy 18 mục thực sự mới, tương ứng 36 câu. Manifest và nhãn câu hỏi giữ nguyên. Khi đọc nhóm theo mục, hai tên mới trong JSON thô được quy về mục đã gặp. “Khuyến dưỡng tằm giả” từng được chú giải là “Khuyến dưỡng tàm giả” và “Khuyến quới nhân” từng có bản ghi kiểm tra gán nguồn.

Bộ gồm 24 câu nghị luận, 20 câu về lời khuyên, 20 câu truyện và 8 câu hướng dẫn thực hành. Có 46 câu cần nối qua trang và 26 câu có hai đầu đường dẫn trên cùng trang. Trong nhóm cùng trang, 16 câu dùng hai bản ghi trong một đoạn in và 10 câu dùng hai đoạn in khác nhau. Đối chứng được cấp trang của hai phương án và chỉ dựa vào trang chủ đề trả lời đúng 26 câu, sai 4 câu và từ chối 42 câu.

Mã suy luận giữ ở commit `b0d1f60`. Bộ câu hỏi và mã chấm được khóa tại `a2109bd` trước lượt chấm. [Tập 72 câu](../data/long-thu-holdout-72.tsv) · [Manifest](../data/long-thu-holdout-72-lock.json)

| Cấu hình | Đúng phương án | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: | ---: |
| TF–IDF theo bản ghi | 67/72 | 62/72 | 55/72 |
| TF–IDF có ngữ cảnh | 68/72 | 63/72 | 23/72 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 71/72 | 68/72 | 44/72 |
| Pipeline trước bước xác minh bản ghi đích | 72/72 | 69/72 | 63/72 |
| Pipeline đã khóa | **72/72** | **69/72** | **64/72** |
| Đồ thị tự trích khi được cấp đúng mã bản ghi | 72/72 | 72/72 | 72/72 |

| Nhóm | Khớp đường dẫn |
| --- | ---: |
| Nối qua trang | 38/46 |
| Cùng trang, khác đoạn in | 10/10 |
| Cùng trang, cùng đoạn in | 16/16 |
| Mục mới sau đối chiếu tiêu đề | 34/36 |
| Mục đã gặp | 30/36 |
| Qua trang trong mục mới | 16/18 |
| Qua trang trong mục đã gặp | 22/28 |
| Nghị luận | 23/24 |
| Truyện | 19/20 |
| Lời khuyên | 16/20 |
| Hướng dẫn thực hành | 6/8 |

Bản ghi chuẩn nằm trong top 5 ở 71/72 câu. Bước xác minh bản ghi đích sửa 33-A bằng cách chọn câu giải thích năm uẩn che khuất chân tánh. Ở 07-A, nó đổi sang đoạn nêu phép ví cỗ xe nhỏ, còn đoạn chuẩn nằm ở vế tiếp nói chiếc xe chỉ chở được một người. Cả 63 dự đoán vốn khớp đường dẫn ở bước trước giữ kết quả đúng.

| Câu | Lỗi theo nhãn đã khóa |
| --- | --- |
| 04-B | Trang 38 thay cho trang 39. Chọn câu hỏi dẫn nhập thay cho vế nói biết lúc lâm chung. |
| 07-A | Trang 55. Chọn vế đưa ra hình ảnh cỗ xe nhỏ thay cho vế nêu số người được chở. |
| 08-B | Trang 56. Chọn vế nêu số người được khuyên tu thay cho danh xưng “chân Bồ Tát” ở vế tiếp. Đây là câu duy nhất thiếu bản ghi chuẩn trong top 5. |
| 15-A | Trang 87. Chọn lời kể thấy người hỏi và Phật đáp thay cho lời giải rõ đã có thiên nhãn và chưa có thiên nhĩ. |
| 22-B | Trang 91 thay cho trang 93. Chọn lời mở đầu khuyên người làm nghề thuốc thay cho câu cuối mời họ noi gương người thầy thuốc. |
| 26-A | Trang 100. Chọn vế nói phước hiện đời thay cho vế nêu bậc vãng sanh về sau. |
| 27-B | Trang 104. Chọn vế nói thời giờ qua nhanh thay cho vế nói thân khó gìn giữ. |
| 30-B | Trang 110 thay cho trang 111. Chọn lời nói gột nghiệp từ miệng thay cho lời nói về điều tai nghe. |

Tập 72 câu cho phép kiểm tra lần đầu trên nhiều mục của cùng ấn bản. Cả tám lỗi thuộc nhóm qua trang, gồm ba lỗi lệch trang và năm lỗi đúng trang nhưng sai bản ghi. Kết quả 38/46 trên nhóm qua trang cho thấy khả năng nối bằng chứng còn phụ thuộc việc phân biệt các vế gần nghĩa.

#### Chấm lại sau khi xác minh chi tiết được hỏi

Bước mới kiểm tra chi tiết mà gợi ý yêu cầu trong mục đã chọn. Khi câu hỏi cần số người, danh xưng hoặc bậc vãng sanh, hệ thống kiểm tra bản ghi có chứa loại thông tin đó rồi dùng Qwen đối chiếu với gợi ý và vế đứng trước. Khi gợi ý mô tả lời hỏi hoặc lời đáp, hệ thống xét dấu hiệu hỏi–đáp của bản ghi. Với gợi ý nói rõ thứ tự hoặc kết quả của hành động, hệ thống chấm riêng chi tiết chính và dùng ngữ cảnh trong mục để giải tham chiếu. Các ứng viên đến từ bản ghi lân cận và danh sách đã truy hồi trong cùng mục.

| Chỉ số trên cùng 72 câu | Lượt đầu | Lượt chấm lại |
| --- | ---: | ---: |
| Đúng phương án và trang | 69/72 | **72/72** |
| Khớp đường dẫn | 64/72 | **72/72** |
| Khớp đường dẫn trên nhóm qua trang | 38/46 | **46/46** |
| Bản ghi chuẩn trong top 5 | 71/72 | **72/72** |

Chạy lại toàn bộ pipeline với cùng chú giải, corpus, PDF và checkpoint sửa cả tám lỗi. Các câu 04-B, 22-B và 30-B trở về đúng trang 39, 93 và 111. Năm câu còn lại được đổi sang đúng bản ghi trên trang đã chọn. Ở 08-B, hệ thống đi từ vế nêu số người được khuyên tới bản ghi liền sau có danh xưng “chân Bồ Tát”, dù bản ghi đó vắng khỏi top 5 trước bước mới. Cả 64 đường dẫn đúng ở lượt đầu giữ nguyên. Phép kiểm tra riêng bước mới trên đầu ra đã lưu của bộ 36 câu giữ 36/36 đường dẫn.

Điểm 72/72 là kết quả chấm lại sau khi phân tích lỗi trên chính tập này. Điểm 64/72 là mốc lượt đầu của tập 72 câu mới.

### Bộ 96 câu trên văn bản chính và phần cuối sách

Bộ mới gồm 48 cặp câu hỏi cân bằng A/B, có 48 nhãn nguồn và bằng chứng trải trên 72 trang PDF. Các bản ghi và đoạn in chứa đáp án tách khỏi những bộ đã chú giải. Ba trang 150, 153 và 155 lần đầu được dùng làm trang đáp án. Có 62 câu nối hai trang liền kề. Trong 34 câu còn lại, 26 câu nối hai đoạn in trên cùng trang và 8 câu nối hai bản ghi trong một đoạn in. Đối chứng chỉ dựa vào trang chủ đề, dù được cấp trang của hai phương án, trả lời đúng 34 câu, sai 8 câu và từ chối 54 câu.

Tám câu kiểm tra bốn tiêu đề in ở cuối sách gồm *Lời mộng ký của Lý Ngạn Bật*, *Tự lợi, lợi tha*, *Kết luận* và *Chung yếu ngôn*. Nhãn nguồn của các câu này dựa trên tiêu đề in và được khóa cùng chú giải ở commit `6eaa719` trước khi chấm. Lượt đầu giữ mã suy luận ở `998b007` và dùng lại cùng checkpoint Qwen. Pipeline nhận bản ghi chủ đề và hai mô tả bằng chữ. Để khớp đường dẫn, hệ thống phải xác định đúng nguồn chung, bản ghi đích và trang PDF. [Tập 96 câu](../data/long-thu-holdout-96.tsv) · [Manifest](../data/long-thu-holdout-96-lock.json)

Đối chiếu chỉ mục nguồn với bản in cho thấy cả tám bản ghi ở phần cuối sách mang cùng nhãn `section_viet` là lời bạt của Lưu Thị Chế. Bộ tách mục chỉ xét các tiêu đề có trong danh mục này. Bảy bản ghi được gán về lời bạt, còn một bản ghi ở *Chung yếu ngôn* được gán về *Long Thơ Tịnh Độ* theo tên sách xuất hiện trong câu. Cả tám bản ghi đều định vị được trong lớp chữ PDF. Lỗi xuất hiện ở bước lập phạm vi và gán nguồn trước khi Qwen xếp hạng.

| Cấu hình | Đúng phương án | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: | ---: |
| TF–IDF và đồ thị | 87/96 | 82/96 | 57/96 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 92/96 | 87/96 | 47/96 |
| Pipeline trước bước xác minh chi tiết | 92/96 | 89/96 | 77/96 |
| Pipeline đã khóa | **92/96** | **89/96** | **77/96** |
| Đồ thị tự trích, cấp sẵn mã ứng viên | 89/96 | 89/96 | 88/96 |
| Đồ thị dùng nhãn đã đối chiếu PDF, cấp sẵn mã ứng viên | 96/96 | 96/96 | 96/96 |

| Nhóm | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: |
| Phần chính | 86/88 | 77/88 |
| Nối qua trang ở phần chính | 52/54 | 47/54 |
| Nối qua trang, toàn bộ | 55/62 | 47/62 |
| Cùng trang, khác đoạn in | 26/26 | 23/26 |
| Cùng đoạn in | 8/8 | 7/8 |
| Phần cuối sách | 3/8 | 0/8 |

Bước xác minh chi tiết giữ nguyên kết quả so với bước liền trước trên bộ mới. Bản ghi chuẩn xuất hiện trong top 5 ở 90/96 câu, gồm 86/88 câu phần chính. Trong 11 lỗi ở phần chính, hai câu lệch trang, chín câu đúng trang nhưng sai bản ghi, và chín câu đã có bản ghi chuẩn trong top 5. Phép bỏ đoạn chủ đề của Qwen trả lời đúng 48/96 phương án.

| Câu ở phần chính | Lỗi đối chiếu với bản in |
| --- | --- |
| 05-A | Trang 31 thay cho trang 32. Chọn lời giải thích việc chấp xác thân thay cho vế dịch thơ ví người tu thành tiên với kẻ giữ xác. |
| 05-B | Trang 30 thay cho trang 29. Chọn lời phản bác thay cho lời nêu quan niệm khỏi cầu gặp Di Đà. |
| 10-B | Trang 40. Chọn vế nói hoa sen xuất hiện thay cho vế nói người sinh trong sen thoát luân hồi. |
| 14-A | Trang 56. Chọn vế nêu số người được khuyên thay cho vế dịch về phước đức của người khuyên. Bản ghi chuẩn vắng ở top 5. |
| 14-B | Trang 55. Chọn vế nói cả hai chịu khổ luân hồi thay cho vế nêu việc gây thù và báo oán. |
| 17-A | Trang 59. Chọn lời dẫn vào lời nguyện thay cho câu thệ sẽ không thành Phật nếu điều nguyện chưa thực hiện. |
| 28-B | Trang 121. Chọn vế kể nhân vật lặp lại việc niệm thay cho vế nói về sau ngủ yên. |
| 34-A | Trang 103. Chọn vế nói phước đời này thay cho vế nói tránh bậc vãng sanh thấp nhất. |
| 35-A | Trang 110. Chọn lời ví thức ăn với đồ cho chó thay cho câu kể quả báo sinh làm chó. |
| 42-B | Trang 135. Chọn câu kể lại điềm mộng thay cho lời răn về của bất nghĩa. Bản ghi chuẩn vắng ở top 5. |
| 44-A | Trang 137. Chọn lời giải thích ở sau thay cho vế khuyên thương xót người thiếu sáng suốt. |

Ở phần cuối sách, bốn câu sai phương án (45-B, 46-A, 47-A, 48-A), một câu lệch trang (48-B), một câu sai bản ghi trên đúng trang (45-A) và hai câu đúng cả bản ghi lẫn trang nhưng sai nguồn (46-B, 47-B). Chẳng hạn 46-B chọn đúng lời người chép ở trang 151, rồi dẫn về lời bạt của Lưu Thị Chế thay vì *Lời mộng ký của Lý Ngạn Bật*. Đồ thị tự trích chỉ khớp 88/96 đường dẫn ngay cả khi đã biết mã hai ứng viên, với cả tám câu chưa khớp thuộc phần cuối sách.

Tỉ lệ khớp đường dẫn lượt đầu là **80,2%** trên cả bộ và **87,5%** trong phần chính. Tập này kiểm tra đoạn bằng chứng mới trong cùng ấn bản, với các đường dẫn qua trang giới hạn ở hai trang liền kề. Kết quả cho thấy truy hồi trong phần chính thường đưa bản ghi chuẩn vào danh sách ứng viên. Việc chọn đúng vế và nhận diện ranh giới mục cuối sách vẫn ảnh hưởng trực tiếp đến độ chính xác của đường dẫn.

#### Chấm lại sau khi nhận diện tiêu đề in ở cuối sách

Từ dấu hết quyển cuối, bộ tách mục dùng kiểu chữ, độ thụt lề và khoảng cách dòng trong PDF để nhận ra tiêu đề bị thiếu trong `section_viet`. Mỗi mục kéo dài đến tiêu đề kế tiếp, kể cả khi sang trang. Tiêu đề lặp trên cùng trang giữ nguyên phạm vi. Trích dẫn rõ nguồn vẫn giữ liên kết riêng. Khi một đoạn chỉ nhắc tên quyển sách mà nằm trong một mục mới nhận ra, nguồn của đoạn là mục chứa nó.

Đối chiếu toàn bộ corpus cho thấy các thay đổi nguồn tập trung ở trang 148–155. Phép thử cấp sẵn mã hai ứng viên nâng số đường dẫn khớp từ 88/96 lên 96/96, trong đó phần cuối sách tăng từ 0/8 lên 8/8. Hai nhãn trong bộ 14 câu cũ (`long-thu-fresh.tsv`, trang 149 và 152) dùng tên sách được nhắc trong đoạn làm nguồn. Chúng khác với phạm vi mục in mà bản mới nhận diện. Chú giải gốc của các bộ được giữ để đối chiếu kết quả lịch sử.

| Chỉ số trên cùng 96 câu | Lượt đầu | Lượt chấm lại |
| --- | ---: | ---: |
| Đúng phương án | 92/96 | 96/96 |
| Đúng phương án và trang | 89/96 | 94/96 |
| Khớp đường dẫn | 77/96 | **84/96** |
| Khớp đường dẫn nối qua trang | 47/62 | 54/62 |
| Khớp đường dẫn ở phần chính | 77/88 | 77/88 |
| Khớp đường dẫn ở phần cuối sách | 0/8 | **7/8** |
| Bản ghi chuẩn trong top 5 | 90/96 | 94/96 |

Lượt chấm lại ở commit `a9e366a` dùng cùng chú giải, corpus, PDF và checkpoint. Cả 88 dự đoán ở phần chính giống lượt đầu. Bảy câu cuối sách khớp thêm đường dẫn. Câu 45-A đã về đúng nguồn *Lời mộng ký của Lý Ngạn Bật* và đúng trang 150. Hệ thống chọn lời dặn Ngạn Bật dậy ăn cháo, còn đoạn bằng chứng chuẩn kể việc ông đã thức dậy, ăn cháo và khỏi bệnh. Điểm 84/96 (87,5%) là kết quả chấm lại sau khi sửa lỗi nguồn trên chính bộ này.

#### Chấm lại sau khi phân biệt lời thoại và lời kể

Ở 45-A, bản ghi chuẩn đã đứng thứ hai trong danh sách truy hồi. Hai bản ghi chia sẻ phần nói về ăn cháo và khỏi bệnh. Bản in cho thấy lời dặn nằm cuối đoạn mở bằng dấu gạch đầu lời thoại, còn câu kể mở đầu đoạn kế tiếp bằng “Bấy giờ”. Khi gợi ý yêu cầu một sự việc đã được kể, bước chọn bản ghi kiểm tra đoạn liền sau trong cùng nguồn và trang. Hệ thống ưu tiên câu mở đầu lời kể nếu PDF xác nhận có ranh giới đoạn và câu kể lặp lại phần lớn nội dung hành động ở cuối lời thoại.

| Chỉ số trên cùng 96 câu | Sau sửa nguồn | Sau phân biệt lời thoại và lời kể |
| --- | ---: | ---: |
| Đúng phương án và trang | 94/96 | 94/96 |
| Khớp đường dẫn | 84/96 | **85/96** |
| Khớp đường dẫn nối qua trang | 54/62 | 55/62 |
| Khớp đường dẫn ở phần chính | 77/88 | 77/88 |
| Khớp đường dẫn ở phần cuối sách | 7/8 | **8/8** |

Lượt chấm lại ở commit `a311261` dùng cùng chú giải, corpus, PDF và checkpoint. Câu 45-A chọn đúng bản ghi `g1-long-thu-d78573565870` ở trang 150. Hai câu 45-A và 45-B dùng chung mô tả ứng viên, nên bản ghi phía A thay đổi ở cả hai câu. Dự đoán cuối của 45-B và 94 câu còn lại giống lượt trước. Mười một lỗi còn lại nằm ở phần chính, gồm hai câu lệch trang và chín câu đúng trang nhưng sai bản ghi.

#### Chấm lại sau khi xác minh vai trò của bản ghi ở trang liền kề

Ở 05-A, lời bình về chấp thân xác ở trang 31 cùng chủ đề với bản dịch thơ, nhưng phép ví được hỏi nằm sau dấu “Nghĩa là” ở trang 32. Ở 05-B, lời phản bác ở trang 30 nhắc lại nội dung gần giống gợi ý. Đoạn ở trang 29 trình bày quan niệm của người tham thiền dưới lời dẫn trong cùng đoạn in, rồi tác giả phản bác ở đoạn kế tiếp.

Khi gợi ý yêu cầu bản dịch hoặc một quan niệm được thuật lại, bước xác minh xét các ứng viên cùng nguồn ở trang liền kề nếu bản ghi đã chọn thiếu dấu hiệu của loại bằng chứng đó. Hệ thống kiểm tra dấu dịch nghĩa hoặc lời dẫn quan niệm trong đoạn in, sau đó dùng Qwen đối chiếu nội dung ngay trong bản ghi. Chú giải, lớp chữ PDF và các liên kết nguồn được giữ như lượt trước.

| Chỉ số trên cùng 96 câu | Lượt trước | Sau xác minh vai trò |
| --- | ---: | ---: |
| Đúng phương án và trang | 94/96 | **96/96** |
| Khớp đường dẫn | 85/96 | **87/96** |
| Khớp đường dẫn nối qua trang | 55/62 | 57/62 |
| Khớp đường dẫn ở phần chính | 77/88 | 79/88 |
| Khớp đường dẫn ở phần cuối sách | 8/8 | 8/8 |

Lượt chấm lại ở `af904e8` đưa 05-A từ trang 31 về đúng bản dịch ở trang 32 và 05-B từ trang 30 về đúng đoạn nêu quan niệm ở trang 29. Cả hai bản ghi khớp chú giải. Dự đoán của 94 câu còn lại giống lượt trước. Chín lỗi còn lại đều đúng trang và sai bản ghi trong phần chính. Điểm 87/96 (90,6%) là kết quả chấm lại trên cùng bộ 96 câu.

#### Chấm lại sau khi đối chiếu các vế liền nhau trên cùng trang

Trong chín lỗi ở lượt trước, tám bản ghi chuẩn nằm liền kề bản ghi được chọn. Nhiều gợi ý nhắc cả bối cảnh và điều cần tìm. Ví dụ, ở 10-B, bản ghi được chọn nói hoa sen xuất hiện, còn vế sau mới kể việc thoát khỏi luân hồi. Ở 14-A, số người được khuyên nằm ở vế trước và phước đức của người khuyên nằm ở vế tiếp theo. Ứng viên chuẩn của 14-A vắng trong top 5, vì vậy mở rộng đến bản ghi liền kề giúp đưa vế này vào phép so sánh.

Bước mới tách chi tiết được hỏi khỏi phần dẫn của gợi ý. Qwen chấm riêng bản ghi với chi tiết đó và chấm lại khi có các vế liền kề làm ngữ cảnh. Hệ thống chỉ đổi bản ghi nếu điểm đối chiếu trực tiếp tăng và có thêm tín hiệu xác nhận. Phạm vi so sánh là bản ghi liền trước hoặc liền sau thuộc cùng nguồn và cùng trang. Nếu một bước trước đã đổi bản ghi sau khi xác minh chi tiết cụ thể, bước này giữ kết quả đó. Vế trước còn dang dở chỉ được dùng làm đáp án thay thế khi gợi ý yêu cầu chính phần dẫn vào ý kế tiếp.

Thử nghiệm bước mới trên đầu ra đã lưu của bộ 72 câu giữ 72/72 đường dẫn. Trên bộ 36 câu, bản thử cho phép quay về vế dẫn làm giảm điểm xuống 33/36. Điều kiện kiểm tra vế dang dở khôi phục 36/36 trên cùng đầu ra. Hai phép kiểm tra này chạy lại bước chọn bản ghi với checkpoint đã ghim.

| Chỉ số trên cùng 96 câu | Lượt trước | Sau đối chiếu các vế |
| --- | ---: | ---: |
| Đúng phương án và trang | 96/96 | 96/96 |
| Khớp đường dẫn | 87/96 | **93/96** |
| Khớp đường dẫn nối qua trang | 57/62 | 61/62 |
| Khớp đường dẫn ở phần chính | 79/88 | 85/88 |
| Khớp đường dẫn ở phần cuối sách | 8/8 | 8/8 |
| Bản ghi chuẩn trong top 5 | 94/96 | 95/96 |

Lượt chạy toàn bộ ở `091bb95` dùng cùng chú giải, corpus, PDF và Qwen3-Reranker-0.6B. Sáu câu được sửa là 10-B, 14-A, 14-B, 17-A, 34-A và 35-A. Dự đoán của 90 câu còn lại giống lượt trước. Điểm 93/96 (96,9%) đo kết quả chấm lại trên cùng bộ câu hỏi.

| Câu còn sai | Trang PDF | Bản ghi được chọn và bằng chứng chuẩn |
| --- | ---: | --- |
| 28-B | 121 | Chọn việc lặp lại lời niệm. Bản ghi liền sau mới nêu kết quả ngủ yên về sau. |
| 42-B | 135 | Chọn việc thuật lại giấc mộng. Lời răn về của bất nghĩa nằm xa hơn trên cùng trang và vẫn vắng khỏi top 5. |
| 44-A | 137 | Chọn lời giải thích vì sao người đó làm điều sai. Bản ghi liền sau mới trực tiếp khuyên thương xót họ. |

#### Chấm lại sau khi xác minh vai trò diễn ngôn trong đoạn văn

Bước xác minh dùng các dấu hiệu trong bản in để phân biệt ba vai trò. Với gợi ý hỏi hiệu quả kéo dài, hệ thống tìm vế liền sau phần nêu hành động và kiểm tra mốc thời gian chỉ sự tiếp diễn. Với lời khuyên, hệ thống kiểm tra vế kế tiếp trong cùng đoạn in khi bản ghi đang chọn chỉ nêu nguyên nhân. Với bài học hoặc nhận xét rút ra từ chuyện kể, hệ thống tìm trên toàn trang trong cùng nguồn để lấy câu chứa kết luận hoặc câu đi ngay sau cụm dẫn kết luận. Qwen đối chiếu nội dung của ứng viên đã qua các điều kiện này.

| Câu | Trang PDF | Bằng chứng phù hợp với vai trò được hỏi |
| --- | ---: | --- |
| 28-B | 121 | Vế bắt đầu bằng “từ đây” kể kết quả ngủ yên về sau. |
| 42-B | 135 | Vế nói của bất nghĩa đáng dè chừng, liền sau “Do đây xem đó”. Vế này cách dự đoán cũ 12 vị trí trong thứ tự bản ghi. |
| 44-A | 137 | Vế bắt đầu bằng “Ta phải” trực tiếp khuyên thương xót người chưa sáng suốt. |

Chạy lại các bước xác minh trên đầu ra đã lưu của hai bộ đối chứng giữ 72/72 và 36/36 đường dẫn. Trong trường hợp 42-B, giới hạn truy hồi cũ không đưa bản ghi chuẩn vào top 5. Việc tìm các vế có dấu hiệu kết luận trong cùng nguồn và trang đưa bản ghi này vào phép đối chiếu.

| Chỉ số trên cùng 96 câu | Lượt trước | Sau xác minh vai trò diễn ngôn |
| --- | ---: | ---: |
| Đúng phương án và trang | 96/96 | 96/96 |
| Khớp đường dẫn | 93/96 | **96/96** |
| Khớp đường dẫn nối qua trang | 61/62 | **62/62** |
| Khớp đường dẫn ở phần chính | 85/88 | 88/88 |
| Khớp đường dẫn ở phần cuối sách | 8/8 | 8/8 |
| Bản ghi chuẩn trong top 5 | 95/96 | 96/96 |

Lượt chạy toàn bộ ở `e42a4c3` sửa cả ba câu 28-B, 42-B và 44-A. Dự đoán của 93 câu còn lại giống lượt trước. Lượt đầu trên tập 96 câu đạt 77/96 đường dẫn. Mốc 96/96 đo lượt chấm lại trên chính tập đó sau khi phân tích và sửa lỗi.

### Bộ 48 câu mới với đường dẫn qua trang dài hơn

Bộ gồm 24 cặp A/B tại 20 mục. Hai phương án trong mỗi cặp thuộc hai mục in khác nhau, với cách mô tả giữ nguyên khi đổi đoạn chủ đề. Mỗi câu dùng hai đầu bằng chứng ở hai trang khác nhau. Có 32 câu cách một trang, 12 câu cách hai trang và 4 câu cách ba trang. Bộ trước có 62 câu nối qua trang và tất cả đều nằm ở hai trang liền kề.

Đã đối chiếu 48 bản ghi và tiêu đề mục trên PDF. Bằng chứng trải trên 39 trang và 47 đoạn in, độc lập với đoạn bằng chứng của các bộ trước và tách khỏi các trang phát triển. Hai bản ghi ở trang 29 nằm trong cùng một đoạn in của bộ mới. Các trang PDF có thể xuất hiện lại vì cả hai phép thử dùng cùng ấn bản. Cả tập gồm 28 câu nghị luận, 6 câu thực hành, 6 câu truyện, 6 câu phần cuối sách và 2 câu về lời khuyên.

Có 9 câu mà trang phương án nhiễu gần đoạn chủ đề hơn trang đáp án và 5 câu bằng khoảng cách. Khi cấp sẵn trang của hai phương án, đối chứng chọn trang gần nhất đúng 34/48, sai 9/48 và từ chối 5/48. Đối chứng chỉ chọn phương án cùng trang chủ đề sai 3 câu và từ chối 45 câu. Mã suy luận khóa ở `dfa6833`. Tập câu hỏi cùng mã chấm khóa ở `c8799f3` trước lượt chạy Qwen. [Tập 48 câu](../data/long-thu-hard-48.tsv) · [Manifest](../data/long-thu-hard-48-lock.json)

| Cấu hình | Đúng phương án | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: | ---: |
| TF–IDF và đồ thị | 42/48 | 40/48 | 31/48 |
| Qwen xếp hạng theo ngữ cảnh và đồ thị | 44/48 | 42/48 | 17/48 |
| Pipeline đã khóa | **45/48** | **42/48** | **37/48** |
| Đồ thị tự trích, cấp sẵn mã ứng viên | 44/48 | 44/48 | 44/48 |
| Đồ thị dùng nhãn đã kiểm chứng, cấp sẵn mã ứng viên | 48/48 | 48/48 | 48/48 |

| Nhóm câu | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: |
| Hai trang liền kề | 28/32 | 24/32 |
| Cách ít nhất hai trang | 14/16 | 13/16 |
| Phương án nhiễu gần trang chủ đề hơn | 8/9 | 8/9 |
| Hai phương án cách trang chủ đề bằng nhau | 4/5 | 3/5 |
| Phần cuối sách | 6/6 | 5/6 |

Lượt đầu khớp 37/48 đường dẫn (77,1%). Bước xác minh vai trò diễn ngôn giữ kết quả của bước liền trước trên bộ mới. Bản ghi đích xuất hiện trong top 5 ở 40/48 câu. Đồ thị tự trích còn thiếu đường dẫn ở bốn câu khi đã cấp đúng mã ứng viên. Ở 14-B và 15-B, bản ghi ở trang 80 có nguồn hẹp là bài kệ của Duy Ngạn, trong khi câu hỏi cần nối theo mục Duy Ngạn chứa bài kệ. Ở 16-B và 17-B, đoạn nói về rủi ro sinh nở ở trang 112 bị gán theo chú chân ngôn thay cho mục *Khuyến thất nữ*.

| Dạng lỗi ở lượt đầu | Câu | Quan sát |
| --- | --- | --- |
| Sai phương án | 02-A, 14-B, 17-B | Một câu chọn nhầm gợi ý theo từ khóa niệm Phật. Hai câu gặp lỗi gán nguồn ở một đầu đường dẫn. |
| Đúng phương án, sai trang | 04-B, 11-A, 15-B | Hai câu chọn câu bình luận cùng mục ở trang khác. Câu 15-B thiếu cạnh nối bản ghi đích từ mục in. |
| Đúng trang, sai bản ghi | 05-B, 16-B, 18-A, 19-A, 23-A | Hệ thống nhầm vế nội dung với lời dẫn, lời nhắc chung hoặc đoạn cùng chủ đề. |

Ở 03-B, đoạn chủ đề trang 20 nêu việc hiểu nhân quả để tránh điều dữ. Phương án nhiễu nằm ở trang 18. Pipeline nối qua mục *Tịnh độ khởi lòng tin thứ hai* tới đúng phép ví tội hoa héo rụng và phước quả thành tựu ở trang 23. Kết quả của nhóm cách ít nhất hai trang cho thấy pipeline nối được bằng chứng xa trong cùng mục in. Tỉ lệ khớp của nhóm này dựa trên 16 câu, với thành phần mục khác nhóm hai trang liền kề.

#### Chấm lại sau khi nối bản ghi với mục in chứa nó

Chỉ mục lưu cả nguồn trích cụ thể và mục in bao quanh mỗi bản ghi định vị được trong PDF. Với câu hỏi tìm đoạn trong cùng mục, đường dẫn đi từ bản ghi chủ đề qua mục in tới bản ghi đích và trang PDF. Khi nguồn trích thu hẹp danh sách ứng viên, hệ thống tìm thêm bản ghi trong mục in. Qwen đối chiếu gợi ý với bản ghi đứng riêng và với bản ghi có vế trước làm ngữ cảnh. Nếu đoạn chủ đề đã thuộc đúng mục in, một bản ghi đích được bước xác minh bằng chứng chọn lại trong mục đó được ưu tiên giữ.

Lượt chạy đầu cuối ở `2514cea` dùng lại bộ 48 câu, PDF và checkpoint Qwen ban đầu. Kết quả của cấu hình cũ được tái lập trong cùng lượt chạy.

| Độ đo | Lượt đầu | Chấm lại |
| --- | ---: | ---: |
| Đúng phương án | 45/48 | **48/48** |
| Đúng phương án và trang PDF | 42/48 | **46/48** |
| Khớp đường dẫn bằng chứng | 37/48 (77,1%) | **41/48 (85,4%)** |
| Khớp đường dẫn khi cấp sẵn hai mã ứng viên | 44/48 | **48/48** |

Cả bốn câu lỗi gán nguồn đã khớp đường dẫn. Hai câu 14-B và 15-B nối qua mục Duy Ngạn, lần lượt đến trang 79 và 80. Hai câu 16-B và 17-B nối qua mục *Khuyến thất nữ*, lần lượt đến trang 113 và 112. Nhóm trang liền kề vì vậy tăng từ 24/32 lên 28/32 đường dẫn. Nhóm cách ít nhất hai trang đạt 13/16. Bản ghi chuẩn xuất hiện trong top 5 ở 43/48 câu.

Câu 02-A đã đúng phương án và trang 20. Nó thuộc nhóm năm câu đúng trang nhưng lấy sai bản ghi, cùng với 05-B, 18-A, 19-A và 23-A. Hai câu lệch trang là 04-B (29 thay vì 27) và 11-A (34 thay vì 35). Điểm 41/48 phản ánh lượt chấm lại trên chính bộ đã dùng để phân tích lỗi. Áp dụng riêng bước mới lên đầu ra đã lưu của hai bộ cũ cho kết quả 72/72 và 96/96 đường dẫn.

#### Chấm lại sau khi xác minh bản ghi đích trong mục in

Sau khi chọn phương án và mục in, hệ thống xét các bản ghi gần nhất theo điểm từ vựng trên toàn mục cùng những ứng viên đã truy hồi. Với gợi ý yêu cầu một dạng bằng chứng cụ thể, hệ thống kiểm tra dấu hiệu ngay trong PDF, như mục liệt kê, lời định nghĩa có thứ tự, câu kệ hoặc dòng ký tên. Với gợi ý diễn đạt nội dung, Qwen đối chiếu bản ghi đứng riêng và bản ghi kèm vế trước. Chạy lại phép chấm với bản ghi bị ẩn cho biết liệu chi tiết đã có sẵn ở vế trước. Bước này có thể đổi bản ghi đích và trang trong cùng mục in.

Lượt chạy đầu cuối ở `5d9e17e` dùng bộ 48 câu và checkpoint Qwen ban đầu. Cấu hình trước và sau bước xác minh được chấm trong cùng lượt chạy.

| Độ đo | Sau sửa nguồn | Sau xác minh bản ghi |
| --- | ---: | ---: |
| Đúng phương án | 48/48 | **48/48** |
| Đúng phương án và trang PDF | 46/48 | **48/48** |
| Khớp đường dẫn bằng chứng | 41/48 | **48/48** |
| Khớp đường dẫn khi hai trang liền kề | 28/32 | **32/32** |
| Khớp đường dẫn khi cách ít nhất hai trang | 13/16 | **16/16** |

| Câu | Trang trước | Trang sau | Bằng chứng đích |
| --- | ---: | ---: | --- |
| 02-A | 20 | 20 | Lời nhắc xưng danh hiệu Phật để thoát luân hồi |
| 04-B | 29 | 27 | Câu phân biệt pháp thế gian và pháp xuất thế gian |
| 05-B | 32 | 32 | Lời tác giả kể về những người tu Tiên ông từng biết |
| 11-A | 34 | 35 | Định nghĩa Sanh Báo và trường hợp tạo nghiệp đời này, chịu quả đời sau |
| 18-A | 127 | 127 | Đầu danh sách các phép bố thí, có tài thí và pháp thí |
| 19-A | 136 | 136 | Vế kệ nêu trường hợp tu huệ mà thiếu tu phước |
| 23-A | 151 | 151 | Dòng quê quán và ký tên của người chép lời mộng ký |

Ở câu 04-B, trang 28 cũng nhắc cả pháp thế gian lẫn pháp xuất thế gian trong đoạn so sánh Phật giáo với Nho giáo. Chú giải chọn câu phân loại đứng riêng ở trang 27. Đây là trường hợp hai đoạn gần nghĩa mà phép chấm khớp bản ghi phân biệt dựa trên vị trí và vai trò trong văn bản.

Áp dụng riêng bước xác minh mới trên đầu ra đã lưu của các bộ 72 và 96 câu cho kết quả 72/72 và 96/96 đường dẫn. Điểm 48/48 đến từ lượt chấm lại trên chính bộ đã dùng để phân tích lỗi.

### Bộ độc lập 48 câu có bản ghi nhiễu sát đáp án

Mã suy luận khóa ở `b305b37` trước khi chọn bằng chứng. Chú giải ban đầu, bộ chấm và manifest khóa ở `4f0dd4e` trước lần chấm đầu. Phép thử dùng cùng ấn bản PDF, corpus và checkpoint Qwen3-Reranker-0.6B với các lượt trước. [Tập câu hỏi đã hiệu chỉnh theo bản in](../data/long-thu-near-match-48.tsv) · [Manifest hiện tại](../data/long-thu-near-match-48-lock.json)

Bộ có 24 cặp A/B ở 24 mục in, gồm tám nhãn mục chưa từng được chú giải. Đổi bản ghi chủ đề trong mỗi cặp làm đổi đáp án đúng. Đã đối chiếu tiêu đề, đáp án và các đoạn nhiễu trên PDF. 48 bản ghi chuẩn nằm trong 43 đoạn in trên 29 trang. Phép kiểm tra tách bản ghi và đoạn in khỏi các chú giải trước, gồm cả các đoạn nhiễu đã đánh dấu. Có 45 đáp án kèm một bản ghi gần nghĩa cùng mục và cùng trang, trong đó 36 bản ghi nhiễu nằm ngay trong đoạn in của đáp án. Ví dụ, hai gợi ý cùng tả việc khỏi bệnh sau khi niệm Phật, một gợi ý hỏi người bệnh giảm dần qua các ngày và gợi ý kia hỏi cơn run tay dứt để có thể chép hết quyển kinh.

Bộ này tăng độ khó ở việc chọn đúng bản ghi. Pipeline nhận đoạn chủ đề và hai gợi ý để truy hồi trong corpus. Mã bản ghi nhiễu được dùng ở bước chấm. Có 38 câu mà bản ghi chủ đề nằm cùng trang với đáp án và 10 câu qua trang liền kề. Đối chứng chọn trang gần hơn, khi được cấp trang thật của hai phương án, đo mức độ có thể đoán trang từ độ gần. Điểm khớp đường dẫn yêu cầu nối đúng bản ghi chủ đề, mục in, bản ghi đích và trang PDF.

| Cấu hình | Đúng phương án | Đúng phương án và trang | Khớp đường dẫn |
| --- | ---: | ---: | ---: |
| TF–IDF và đồ thị | 46/48 | 44/48 | 38/48 |
| Qwen và đồ thị trước các bước xác minh | 47/48 | 44/48 | 23/48 |
| Pipeline đã khóa | **47/48** | **44/48** | **43/48 (89,6%)** |
| Đồ thị tự trích, cấp sẵn mã hai ứng viên | 46/48 | 46/48 | 46/48 |

Pipeline khớp cả hai đường dẫn ở 20/24 cặp, 36/38 câu cùng trang và 7/10 câu qua trang liền kề. Nhóm bản ghi nhiễu nằm cùng đoạn in đạt 32/36. Cả 16 câu thuộc những mục chưa có nhãn trước đó đều khớp. Bước xác minh bản ghi cuối cho cùng 48 dự đoán với cấu hình ngay trước đó. Khi ẩn đoạn chủ đề, Qwen chọn đúng 24/48 phương án. Đối chứng chọn trang gần hơn được cấp hai trang đúng đạt 44/48 và từ chối bốn câu bằng khoảng cách. Điểm 44/48 của pipeline đo đồng thời phương án và trang, còn điểm khớp đường dẫn kiểm tra thêm bản ghi đích. Pipeline chọn 0/45 bản ghi nhiễu đã đánh dấu.

| Câu | Kết quả lượt đầu | Quan sát đối chiếu PDF |
| --- | --- | --- |
| 02-A | Trang 29 thay cho 28 | Cả hai đoạn nói về giáo pháp thế gian. Chú giải yêu cầu vế nêu sửa tâm và sửa mình ở trang 28. |
| 02-B | Trang 17 thay cho 18 | Hai trang lặp gần như cùng câu hỏi tu Tịnh độ có ích trong đời này hay không. Điểm khớp chính xác dùng vị trí chú giải ở trang 18. |
| 03-B | Từ chối | Đoạn chủ đề thuộc phần mở đầu Quyển 2, còn đoạn đích của chú giải ban đầu thuộc Quyển 1. |
| 04-A | Trang 38 thay cho 39 | Hai đoạn ở hai quyển cũng xuất hiện theo chiều ngược lại. Đồ thị thiếu đường dẫn theo nhãn ban đầu dù đã biết mã hai ứng viên. |
| 08-A | Đúng trang 54, lệch bản ghi | Đoạn được chọn nói tự niệm mười câu khi còn sống. Bản ghi chuẩn thêm chi tiết *mỗi ngày*. |

Điểm 43/48 dùng chú giải ban đầu trên các đoạn mới trong cùng ấn bản. Lượt 48/48 trước đó là lượt chấm lại sau phân tích lỗi, trên bộ có nhiều cặp cách hai hoặc ba trang. Nhóm qua trang của bộ mới chỉ có mười câu liền kề, nên phép thử này chủ yếu đánh giá độ chính xác ở cấp bản ghi.

#### Chấm lại sau khi nhận diện phần mở đầu Quyển 2

Trên trang 39, dòng kết Quyển 1 nằm trước tiêu đề Quyển 2. Đoạn giải thích bốn bản dịch nằm giữa tiêu đề Quyển 2 và mục *Tịnh độ tổng yếu thứ nhất*. Bộ tách phạm vi nay dùng dòng kết quyển để chặn mục trước và dùng tiêu đề quyển mới để gán phần mở đầu. Nó nhận cả tiêu đề có dòng tên tác giả nối tiếp. Đối chiếu chỉ mục trước và sau bản sửa cho thấy 58 bản ghi được bổ sung phạm vi mục tại chín trang mở quyển. Kiểm tra đồ thị khi cấp sẵn các bản ghi ứng viên cho kết quả 48/48, 72/72 và 96/96 trên ba bộ cũ.

Trong chú giải hiệu chỉnh, bản ghi giải thích bốn bản dịch được ghép với lời tác giả nêu cách soạn phần tổng yếu, cả hai ở trang 39 trong phần mở đầu Quyển 2. Việc ghép lại điều chỉnh hai đầu bằng chứng của cặp câu 03-B và 04-A. Gợi ý nhiễu ở 03-A và chú giải của gợi ý nhiễu ở 04-B cũng được cập nhật. Hai lượt chạy có 44 câu cùng đầu vào và chú giải để đối chiếu trực tiếp.

| Độ đo | Lượt đầu, chú giải gốc | Chấm lại, chú giải hiệu chỉnh |
| --- | ---: | ---: |
| Đúng phương án | 47/48 | **48/48** |
| Đúng phương án và trang | 44/48 | **46/48** |
| Khớp đường dẫn | 43/48 | **45/48** |
| Khớp đường dẫn khi cấp sẵn mã hai ứng viên | 46/48 | **48/48** |
| Khớp đường dẫn trên 44 câu cùng đầu vào và chú giải | 41/44 | **41/44** |

Lượt đầu cuối ở `b2fb3fc` trả đúng cả hai bản ghi đích ở trang 39 và dẫn qua phần mở đầu Quyển 2. Cả bốn câu thuộc hai cặp đã hiệu chỉnh đều khớp. Bộ mới có 40 câu cùng trang chủ đề và 8 câu qua trang liền kề, trong đó 7/8 đường dẫn qua trang khớp. Ba lỗi còn lại thuộc 02-A, 02-B và 08-A như lượt đầu.

#### Chấm lại sau khi đối chiếu chi tiết phân biệt trong gợi ý

Sau khi chọn phương án và mục in, pipeline kiểm tra riêng cụm từ mở đầu được trích và chu kỳ lặp nếu gợi ý nêu rõ. Với gợi ý chỉ bước đầu trong một trình tự, Qwen chấm nội dung cả gợi ý và chấm riêng vế mô tả bước đó. Hệ thống đối chiếu các ứng viên trong cùng mục, giữ bản ghi cung cấp chính chi tiết dùng để phân biệt.

Chú giải 02-B được làm rõ bằng cụm mở đầu *Do đây mà nghiệm xét* vì trang 17 và trang 18 có câu hỏi gần như lặp lại. Đây là một gợi ý chung cho cặp 02-A và 02-B. Trang và bản ghi đáp án của cả 48 câu giữ nguyên theo phiên bản đã hiệu chỉnh ranh giới quyển. Có 46 câu cùng đầu vào để so sánh trực tiếp với lượt trước.

Lượt đầu cuối ở `27058ec` dùng cùng checkpoint Qwen3-Reranker-0.6B. Cấu hình cũ chạy với gợi ý đã làm rõ vẫn đạt 45/48 đường dẫn trong cùng lượt đánh giá. Bước mới sửa cả ba điểm chọn sai bản ghi.

| Độ đo | Lượt sửa ranh giới quyển | Lượt xác minh chi tiết |
| --- | ---: | ---: |
| Đúng phương án | 48/48 | **48/48** |
| Đúng phương án và trang PDF | 46/48 | **48/48** |
| Khớp đường dẫn bằng chứng | 45/48 | **48/48** |
| Khớp đường dẫn trên 46 câu cùng đầu vào | 45/46 | **46/46** |

02-A chọn câu nêu *chánh tâm, tu thân* ở trang 28. 02-B chọn câu có cụm mở đầu được yêu cầu ở trang 18. 08-A chọn lời nhắc niệm mười câu *mỗi ngày* ở trang 54. Nhóm qua trang khớp 8/8. Nhóm bản ghi nhiễu nằm cùng đoạn in với đáp án khớp 35/35.

Áp dụng riêng bước mới trên các đầu ra đã lưu cho kết quả 48/48, 72/72 và 96/96 đường dẫn ở ba bộ trước. Điểm 48/48 trên bộ này đến từ lượt chấm lại sau khi đã phân tích lỗi và điều chỉnh một gợi ý.

### Đối chiếu yêu cầu cuối kỳ

Phần thực nghiệm có dữ liệu tiếng Việt kế thừa giữa kỳ, baseline, độ đo tự động cho trang và đường dẫn, ablation và ví dụ lỗi. Yêu cầu LM không quy định số câu tối thiểu hay mức điểm chính xác bắt buộc. Bản báo cáo HCMUS giữ mẫu giữa kỳ theo yêu cầu của nhóm. Quy cách nộp chính thức yêu cầu báo cáo tiếng Anh theo ACL Short Paper, tối đa bốn trang nội dung chính, và liên kết Google Drive tới gói mã, dữ liệu và notebook. [Yêu cầu học phần](../LM-code_requirements.pdf)

## MetaQA-3H Vanilla

Chạy đủ 14.274 câu test theo bản chia chính thức, với các thực thể phim chủ đề được đánh dấu trong dữ liệu. Từ tối đa 12 phim train khác nhau trên mỗi mẫu câu đã che tên phim, hệ thống chọn chuỗi quan hệ dựa trên F1 với tập đáp án train. Tổng cộng dùng 1.800 câu để suy ra nhãn cho 150 mẫu, rồi fit bộ xếp hạng từ vựng. Ba quan hệ người tham gia phim có cạnh ngược, và bước đi ngược loại phim chủ đề theo ngữ nghĩa câu hỏi. Bản dữ liệu có 134.741 dòng đồ thị, trong đó có 133.582 cạnh thuận duy nhất. [MetaQA gốc](https://github.com/yuyuz/MetaQA) · [Bản dữ liệu đã ghim](https://huggingface.co/datasets/camazlucas/MetaQA/tree/f83854092893610686ab19f2038c039afa9bc643)

| Cấu hình | Hits@1 | F1 tập đáp án | Khớp toàn bộ tập đáp án |
| --- | ---: | ---: | ---: |
| Duyệt đầy đủ theo chuỗi từ vựng đầu tiên | 100,00% | 100,00% | 100,00% |
| Beam từ vựng | 90,33% | 49,40% | 24,13% |
| Beam từ vựng có lookahead | 99,68% | 59,85% | 31,94% |
| Beam Qwen | 83,26% | 45,63% | 22,38% |
| Beam Qwen có lookahead | 92,51% | 55,71% | 29,84% |

Beam giữ tối đa hai đỉnh trung gian và thử tối đa năm chuỗi quan hệ. Duyệt đầy đủ đạt trần vì toàn bộ 150 mẫu câu test đã xuất hiện trong train sau khi che tên phim. Mốc này đo thực thi trên đồ thị đầy đủ với chủ đề được cung cấp. Trong thiết lập beam, mức tăng Hits@1 lớn hơn mức tăng F1 vì hệ thống vẫn bỏ sót nhiều đáp án. Trên 424 câu PathQuestion test, lookahead không đổi điểm beam từ vựng ở 82,08% Hits@1. [Kết quả PathQuestion](final-results.md)

## Chạy lại

Hai phép thử dùng Qwen3-Reranker-0.6B, revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`. Chỉ định `--checkpoint` nếu dùng snapshot đã tải. Script MetaQA kiểm tra hash bốn tệp dữ liệu trước khi chạy.

```sh
uv run --locked --extra models python scripts/long_thu_transfer.py ../group1/out/corpus.jsonl \
  --attribution legacy --llm --output runs/long-thu-retrieval-verified-dev
uv run --locked --extra models python scripts/long_thu_transfer.py ../group1/out/corpus.jsonl \
  --split test --attribution legacy --llm
uv run --locked --extra models python scripts/long_thu_transfer.py ../group1/out/corpus.jsonl \
  --split test --attribution structured --llm --output runs/long-thu-test-passages
uv run --locked --extra models python scripts/long_thu_holdout.py ../group1/out/corpus.jsonl \
  --attribution structured --llm
uv run --locked --extra models python scripts/long_thu_holdout.py ../group1/out/corpus.jsonl --llm
uv run --locked --extra models python scripts/long_thu_transfer.py ../group1/out/corpus.jsonl \
  --split test --attribution extended --llm
uv run --locked --extra models python scripts/long_thu_independent.py ../group1/out/corpus.jsonl \
  --attribution extended --llm
uv run --locked --extra models python scripts/long_thu_independent.py ../group1/out/corpus.jsonl \
  --attribution trailing --llm
uv run --locked --extra models python scripts/long_thu_independent.py ../group1/out/corpus.jsonl \
  --attribution scoped --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --attribution scoped --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --attribution cross-page --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --attribution local-references --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset fresh --attribution local-references --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset fresh --attribution document-structure --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset unseen --attribution document-structure --question-wording original --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset unseen --attribution document-structure --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset unseen --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset fresh --attribution layout --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset generalization --attribution layout --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset broad --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset extended-50 --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset diverse-64 --llm
uv run --locked --extra models python scripts/long_thu_generalization.py ../group1/out/corpus.jsonl \
  --dataset boundary-32 --llm
uv run --locked --extra models python scripts/long_thu_matched.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
uv run --locked --extra models python scripts/long_thu_independent.py ../group1/out/corpus.jsonl \
  --attribution layout --llm
uv run --locked --extra models python scripts/metaqa_experiment.py --llm
```

Lần kiểm tra độc lập thứ hai nằm ở `runs/long-thu-independent/`. Các lượt chấm lại dùng `runs/long-thu-independent-trailing/`, `runs/long-thu-independent-scoped/` và `runs/long-thu-independent-scoped-opening/`. Lượt cuối ghi cả kết quả trước và sau bước kiểm tra đoạn mở đầu. Bộ 16 câu lưu lượt đầu ở `runs/long-thu-generalization/` và các lượt chấm lại ở `runs/long-thu-generalization-cross-page/`, `runs/long-thu-generalization-local-references/` và `runs/long-thu-generalization-local-references-evidence/`. Lượt cuối ghi cả kết quả trước và sau bước chọn bản ghi chứa bằng chứng. Chỉ định `--page-text` nếu lớp chữ bản Việt nằm ngoài thư mục `layers` cạnh corpus JSONL. [Nguồn báo cáo mẫu giữa kỳ](../report/hcmus/report.tex)

Bộ 14 câu lưu lượt đầu tại `runs/long-thu-fresh/` và lượt bổ sung cấu trúc tại `runs/long-thu-fresh-document-structure/`. Lượt kiểm tra đoạn in lưu tại `runs/long-thu-fresh-document-structure-reference-verified/` và ghi cả kết quả trước và sau bước kiểm tra. Lượt TF–IDF dùng thư mục `runs/long-thu-fresh-document-structure-cpu/`.

Bộ 20 câu lưu lượt Qwen theo mẫu cũ tại `runs/long-thu-unseen-document-structure-reference-verified/` và lượt theo mẫu mới tại `runs/long-thu-unseen-document-structure-reference-verified-natural/`. Đối chứng TF–IDF dùng `runs/long-thu-unseen-document-structure-cpu/` và `runs/long-thu-unseen-document-structure-natural-cpu/`. Các thư mục có `metrics.json` và `predictions.jsonl`.

Các lượt `layout` trước kiểm tra bằng chứng lưu ở `runs/long-thu-unseen-layout-natural/`, `runs/long-thu-fresh-layout/` và `runs/long-thu-generalization-layout/`. Lượt mới lưu ở `runs/long-thu-unseen-layout-grounded-natural/`, `runs/long-thu-fresh-layout-grounded/`, `runs/long-thu-generalization-layout-grounded/` và `runs/long-thu-independent-layout-grounded/`. Mỗi lượt mới ghi cả kết quả trước và sau khi xác minh bản ghi. Chạy kiểm thử bằng `PYTHONPATH=scripts uv run --locked python -m unittest discover -s tests`.

Lượt đầu trên bộ 32 câu lưu ở `runs/long-thu-broad-e02f585-frozen/`. Lượt kiểm tra từng vế lưu ở `runs/long-thu-broad-layout-clauses-natural/` và đối chứng CPU ở `runs/long-thu-broad-layout-natural-cpu/`. Lượt xác minh bản ghi dùng hậu tố `-layout-anchor-verified`, kèm `-natural` trên hai bộ 20 và 32 câu. Mỗi lượt lưu cả điểm của `joint_context_qwen_layout_clauses` và `joint_context_qwen_layout_anchor_verified`.

Lượt đối chiếu qua trang trên bộ 20 câu nằm ở `runs/long-thu-unseen-layout-page-verified-natural/`. Chỉ số `joint_context_qwen_layout_page_verified` ghi kết quả sau bước này, bên cạnh chỉ số của bước xác minh bản ghi.

Các lượt có bước phân biệt bản ghi dùng hậu tố `-layout-contrast-verified`. Kết quả đầu tiên của bộ 50 câu nằm ở `runs/long-thu-extended-50-layout-contrast-verified-natural/`.

Các lượt truy xuất lại theo loại lời dẫn dùng hậu tố `-layout-role-recovery`, kèm `-natural` cho bộ 64 câu. Chỉ số `joint_context_qwen_layout_role_recovery` ghi kết quả sau bước mới.

Lượt đầu của bộ 32 câu qua ranh giới trang lưu ở `runs/long-thu-boundary-32-layout-preceding-verified-natural/`. Chỉ số chính của cấu hình này là `joint_context_qwen_layout_preceding_verified`.

Lượt kiểm tra mệnh đề trên cùng bộ lưu ở `runs/long-thu-boundary-32-layout-proposition-verified-natural/`. Chỉ số `joint_context_qwen_layout_proposition_verified` ghi kết quả sau bước mới.

Với bộ ghép mục liền kề, đặt biến `ml42_checkpoint` thành đường dẫn tới snapshot Qwen đã ghim. Lượt đầu dùng mã ở commit `8b65311` và lưu tại `runs/long-thu-matched-32-frozen/`. Lượt tìm thêm ứng viên và lượt kiểm tra thứ tự lưu lần lượt tại `runs/long-thu-matched-32-candidate-recovery/` và `runs/long-thu-matched-32-discourse-verified/`. Lệnh hiện tại dùng hậu tố `-detail-verified`.

Lượt đầu trên bộ 36 câu dùng mã ở commit `e27e322` và lưu tại `runs/long-thu-same-page-36-frozen/`. Lượt xác minh bản ghi đích lưu tại `runs/long-thu-same-page-36-endpoint-verified/`. Lệnh hiện tại dùng hậu tố `-detail-verified` và cùng biến checkpoint với bộ ghép mục liền kề.

```sh
uv run --locked --extra models python scripts/long_thu_same_page.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
```

Lượt đầu trên bộ 72 câu dùng mã ở commit `a2109bd` và lưu tại `runs/long-thu-holdout-72-frozen/`. Lệnh hiện tại lưu lượt chấm lại tại `runs/long-thu-holdout-72-detail-verified/`, kèm kết quả trước và sau bước xác minh chi tiết.

```sh
uv run --locked --extra models python scripts/long_thu_holdout_72.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
```

Lượt đầu của bộ 96 câu dùng mã ở commit `6eaa719` và lưu tại `runs/long-thu-holdout-96-frozen/`. Lượt chấm lại sau khi sửa phạm vi cuối sách ở `a9e366a` lưu tại `runs/long-thu-holdout-96-printed-scopes/`. Lượt phân biệt lời thoại và lời kể ở `a311261` lưu tại `runs/long-thu-holdout-96-narrated-outcome/`. Lượt xác minh vai trò ở trang liền kề của `af904e8` lưu tại `runs/long-thu-holdout-96-evidence-form/`. Lượt đối chiếu các vế trên cùng trang ở `091bb95` lưu tại `runs/long-thu-holdout-96-adjacent-verified/`. Lệnh hiện tại lưu lượt xác minh vai trò diễn ngôn vào `runs/long-thu-holdout-96-explicit-roles/`.

```sh
uv run --locked --extra models python scripts/long_thu_holdout_96.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
```

Lượt đầu trên bộ 48 câu dùng mã ở `c8799f3` và lưu đầu ra ở `runs/long-thu-hard-48-frozen/`. Lượt nối qua mục in ở `2514cea` lưu tại `runs/long-thu-hard-48-section-contained/`. Lệnh hiện tại lưu lượt xác minh bản ghi đích tại `runs/long-thu-hard-48-record-verified/`, kèm kết quả trước và sau bước này.

```sh
uv run --locked --extra models python scripts/long_thu_hard_48.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
```

Lượt đầu của bộ có bản ghi nhiễu sát đáp án dùng chú giải và lệnh ở `4f0dd4e`, với đầu ra trong `runs/long-thu-near-match-48-frozen/`. Lượt hiệu chỉnh ranh giới quyển ở `b2fb3fc` lưu tại `runs/long-thu-near-match-48-volume-boundaries/`. Lệnh hiện tại lưu lượt xác minh chi tiết phân biệt tại `runs/long-thu-near-match-48-cue-verified/`.

```sh
uv run --locked --extra models python scripts/long_thu_near_match.py ../group1/out/corpus.jsonl \
  --checkpoint "$ml42_checkpoint"
```

## Biên dịch báo cáo theo mẫu giữa kỳ

Báo cáo dùng XeLaTeX, giữ style, trang bìa, logo, phông chữ, lề và cấu trúc sáu mục của bản giữa kỳ. Trường đóng góp và nhiệm vụ từng người chờ thông tin của nhóm. Nếu máy đang dùng format XeLaTeX cục bộ từ repo giữa kỳ, lệnh dưới đây tái sử dụng format đó.

```sh
ml42_report_dir=$(mktemp -d)
cp -r report/hcmus/. "$ml42_report_dir/"
if test -d ../group1/build/latex/formats; then
  export TEXFORMATS="$(realpath ../group1/build/latex/formats)//:"
fi
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error "$ml42_report_dir/report.tex" &&
  mkdir -p runs/report-hcmus &&
  cp "$ml42_report_dir/report.pdf" runs/report-hcmus/report.pdf
```

| Scenario | Compression Level | Compression Ratio | Fragment Size | Fragment Count | Encryption Mode | Total Time (s) | Throughput (Mbps) | Retransmission Overhead (s) | Explanation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small File | 1 | 0.8500 | 256 KB | 1 | SM4-CBC | 0.0124 | 66.1110 | 0.0008 | 小文件场景下，传输数据量较小，ACFE 主要避免过高的处理和分片开销；最终选择压缩等级 1、分片 256 KB，在保证安全等级的同时降低总时延。 |
| Large File | 3 | 0.4500 | 4 MB | 57 | SM4-CBC | 31.5337 | 133.0101 | 0.2565 | 大文件场景下，压缩能够显著减少实际传输数据量，因此 ACFE 倾向于选择较高压缩等级；当前选择压缩等级 3，并配合 4 MB 分片以降低传输时间。 |
| High Packet Loss | 3 | 0.4500 | 4 MB | 12 | SM4-CBC | 6.5334 | 128.3965 | 0.2700 | 高丢包场景下，分片大小会影响丢包后的重传成本；ACFE 在单片重传代价和分片数量之间折中，选择 4 MB 分片以控制重传开销和 RTT 累积。 |
| High RTT | 3 | 0.4500 | 4 MB | 12 | SM4-CBC | 6.5814 | 127.4601 | 0.1680 | 高 RTT 场景下，过小分片会带来更多往返时延开销，因此 ACFE 倾向于选择较大分片；当前选择 4 MB 分片以减少 RTT 对总时延的放大。 |
| High Security Level | 3 | 0.4500 | 4 MB | 12 | SM4-GCM | 6.4614 | 129.8272 | 0.1080 | 高安全等级下，系统首先满足安全约束，因此只在 Level 3 加密模式中选择；当前选择 SM4-GCM，在满足完整性/认证需求的同时使总时延最小。 |
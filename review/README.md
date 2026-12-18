# 記録デモの出典

- 公開履歴: https://github.com/taku629/whiteboard2repo-demo/pull/1 (2026-11-03)
- `room-v1.json` は初版 `292fb9aef5e242e35e21b721dd07b578a3e9e4b1` の `board.json`。画像は `../samples/paper_rooms_v1.jpg`（同じコミットの `board/v1.jpg` と一致）。
- `room-v2.json` は更新版 `3c4f47ff18c4c71dba0787fa071b648729ed9d54` の `board.json`。画像は `../samples/paper_rooms_v2.jpg`（同じコミットの `board/v2.jpg` と一致）。
- `room-v2-source.zip` はその更新コミットのソースを画像2枚だけ除いて固定保存したものです。ZIP内の生成コードはこのデモでは実行しません。SHA-256: `610c62bbb2a712133a9d204f5bea9ba684bced63c9e89876fc6839a2c0eeee98`。

再取得する場合は公開の `whiteboard2repo-demo` リポジトリのローカル複製で実行してください。

```sh
git archive --format=zip --prefix=whiteboard2repo-recorded-v2/ \
  3c4f47ff18c4c71dba0787fa071b648729ed9d54 -- . ':!board/v1.jpg' ':!board/v2.jpg' > room-v2-source.zip
unzip -t room-v2-source.zip
```

公開PRが記録したテスト件数と変異の判定は当時の結果です。APIは保存済みの2つのグラフの差分だけを計算し、公開デモで新たな画像認識・コード生成・テスト・PR作成は行いません。

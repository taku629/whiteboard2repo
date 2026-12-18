(() => {
  const get = (id) => document.getElementById(id);
  const buttons = [get("show-board"), get("show-diff")];
  let recorded;
  async function show(diff) {
    buttons.forEach((button) => { button.disabled = true; });
    get("result").hidden = true;
    get("state").textContent = "記録を読み込み中…";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    try {
      if (!recorded) {
        const response = await fetch("/api/review/room-booking", {signal: controller.signal});
        if (!response.ok) throw new Error("record unavailable");
        recorded = await response.json();
      }
      const lines = diff ? recorded.summary : [
        ...recorded.before.components.map((component) => component.label + "（" + component.kind + "）"),
        ...recorded.before.notes.map((note) => "ルール: " + note.text)
      ];
      get("result-items").replaceChildren(...lines.map((line) => {
        const li = document.createElement("li");
        li.textContent = line;
        return li;
      }));
      get("result-title").textContent = diff ? "保存済みグラフ間の差分" : "保存済みの認識結果";
      get("result-diagram").textContent = diff ? recorded.diff_mermaid : recorded.mermaid;
      get("result").hidden = false;
      get("state").textContent = diff
        ? "保存済みデータの差分を計算しました。新規の認識や生成は行っていません。"
        : "保存済みデータを表示しました。新規の画像認識は行っていません。";
    } catch (error) {
      get("state").textContent = "記録を読み込めませんでした。下の公開PRから画像・差分・結果を確認できます。";
      recorded = undefined;
    } finally {
      clearTimeout(timer);
      buttons.forEach((button) => { button.disabled = false; });
    }
  }
  buttons[0].addEventListener("click", () => show(false));
  buttons[1].addEventListener("click", () => show(true));
})();

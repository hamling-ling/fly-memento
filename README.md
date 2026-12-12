# fly-memento

罰を覚える二輪の虫。ショウジョウバエのキノコ体を縮約した脳で、Arduino UNO Q の上を走る。前作 [fly-car](https://github.com/hamling-ling/fly-car) は接近と逃避だった。こちらはその後継で、赤（CS+）で受けた罰を、圧縮した「翌日」にも避ける。青は罰なしの安全な色（CS−）である。

**English.** A two-wheel robot whose brain is a reduced fruit-fly mushroom body. The Linux side of an Arduino UNO Q reads colour and steps the neurons; the microcontroller drives FEETECH STS3032 servos on Serial1 (D0/D1) through an FE-URT2. Red is the punished colour (CS+) and blue is the safe colour (CS−). A phone on the same network opens `http://<UNO Q>:8000/` and presses バツ. Deploy with `scripts/deploy_fly-memento.sh` and follow the run with `scripts/logs_fly-memento.sh`. The arena simulation reproduces the research result: spaced training still avoids at 72 h (PI about 70) while massed training has faded (about 45).

## 何をつないでいるか

一本の鎖である。

1. **配線。** オス全脳のコネクトーム（FlyEM MaleCNS v1.0）で、キノコ体の区画と伝達物質を数える。ロボが使うのは、その読み出しから正規化した3区画の重み（おおよそ 0.21 / 0.46 / 0.33）だけ。
2. **力学。** ドーパミン細胞 PPL101（MP1）と PPL103（MV1）の2細胞振動子。差で結ぶ ε は、ギャップ結合の**作業仮説**である。
3. **記憶。** 不安定な痕跡 S、中期の ARM、長期の LTM。分散（間隔が長い）だと LTM が乗り、集中（間隔が短い）だと ARM だけで、疲労で振動が弱る。
4. **行動。** 素朴なときは接近 MBON と回避 MBON が釣り合い、色を見ても舵を切らない（バイアス 0 なら車輪は 0）。PAM の報酬記憶はその色へ近づき、PPL1 の罰記憶はその色からそれる。接近の符号は fly-car の DNa02 と同じで、右眼の接近が左の車輪を速くする。
5. **ロボ。** カメラの赤と青が投射ニューロンになり、脳が 50 Hz（20 ms）で進み、車輪指令は RPC でマイコンへ渡る。

時間は圧縮できる。つまみは `brain/constants.py` の `DEFAULT_COMPRESSION` ひとつで、標準は **5**（1 ロボット秒 = 5 生物分）。生物の 1 時間が 12 秒、24 時間が 4.8 分、72 時間が 14.4 分。振動子・適格痕跡・罰の幅・不応期も同じ倍率で縮むので、生物時間の軌道は圧縮 1 と揃う。振動の 1 周（約 10 生物分）は、標準では約 2 ロボット秒である。

## 置き場所

```
brain/     シミュレーションと実機が共有する脳。時間圧縮は引数
sim/       1 m のアリーナ。分散・集中・εなし・振動子オフ
robot/     UNO Q の App Lab アプリ（Python、バツ画面、STS3032 のスケッチ）
scripts/   UNO Q へ robot/ と brain/ を置き、ログを PC に残す
docs/      数式（MODEL.md）、設計メモ、研究ログ、ポスター、アーカイブした表
tests/     脳の決定性、状態の大きさ、バツ画面
```

## シミュレーション

Linux と Python 3.11 以降。実機は要らない。

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest
python3 -m sim
```

`python3 -m sim` が表と `sim/out/retention.png` を書く。標準は振動子セット 4 個 × 試行 12 で、1 分前後で終わる。研究ログの表（10 セット × 40 試行、PI は 72 時間で分散 約 70、集中 約 45）を、同じ式の短い再実行で並べる。点線がアーカイブ、実線が今回である。`--seeds` と `--trials` で伸ばせる。`--quick` は野生型の 72 時間だけ。

アーカイブそのものは `docs/results/summary_by_condition.csv` にある。

## 実機で教える（約 30 分）

配置と起動はスクリプトで行う。PC からボードへ SSH の鍵で入れること（パスワードを訊かない `BatchMode`）。ボードは Debian の Arduino UNO Q で、`arduino-app-cli` と Docker が入っている。リポジトリのどこからでも実行でき、送り先は `arduino@uno-q-1.local`、置き場所は `~/ArduinoApps/fly-memento` である。

```bash
scripts/deploy_fly-memento.sh
```

- 別のホストへ置くとき: `scripts/deploy_fly-memento.sh arduino@<ホスト名>.local`
- スケッチを必ず作り直すとき: `--rebuild`（`app.yaml` と `sketch/` が前回と違うときもキャッシュを消す）
- SSH せずに、送る中身とスケッチのハッシュだけ見るとき: `--dry-run`

スクリプトは、ボードの `~/ArduinoApps/` にあるアプリを順に `arduino-app-cli app stop` で止める。fly-memento 自身に加え、動いたままの fly-car などもここで降りる。続けて、ラベル `cc.arduino.app.path` のコンテナを消してから、`robot/`（`app.yaml`、`python/`、`sketch/`、`assets/`）をコピーし、共有の `brain/` を `python/brain` に置いて起動する。記憶の `~/fly-memento-data/` は消さない。App Lab はアプリの `python/` を import パスに入れるので、ボード上の `import brain` はそこを読む。Python だけの更新では `.cache` を残し、仮想環境とコンパイル済みのスケッチを次の起動が使う。

手で起動・停止するときは SSH で入る。起動コマンドはシェルに戻る。

```bash
ssh arduino@uno-q-1.local
arduino-app-cli app start ~/ArduinoApps/fly-memento/
arduino-app-cli app stop ~/ArduinoApps/fly-memento/
```

`No Colon In First Item Of Depfile` と出たら、スケッチのキャッシュが壊れている。`scripts/deploy_fly-memento.sh --rebuild` で消してから起動し直す。

ログは PC で取る。画面に流れ、同じ内容が `logs/fly-memento-日時.log` に残る（`logs/` は git に入らない）。Ctrl-C で切る。ファイルは残る。

```bash
scripts/logs_fly-memento.sh
scripts/logs_fly-memento.sh arduino@<ホスト名>.local
```

止まっているときは 1 秒に 1 行。色が見えている、回避している、車輪が回っているあいだは 0.1 秒ごと。罰、報酬、迫り、`pulse`（steps/s）、周、モードが変わったときも 1 行。各行は `red` と `blue`（左眼、右眼）から始まり、`punish`、`rewarded`、`loom`、`avoid`、`mbon`（3 区画）、`ARM`、`LTM`、`pulse`、`drive` が出る。`drive none` は車輪を出した項が無い。`drive loom` は迫りで下がっているあいだである。ボード上で見る場合は `arduino-app-cli app logs ~/ArduinoApps/fly-memento/ --follow --tail 30`。

スマホは同じネットワークで `http://<UNO Q のアドレス>:8000/` を開く。ページは Python 標準ライブラリが出している。起動ログに `バツ画面  http://<この機械のアドレス>:8000/` と出る。App Lab の web_ui ブリックは使っていない。脳と同じプロセスにある方が、ボタン1個には短い。

リポジトリごとボードに置いて App Lab で `robot/` を開いても動く。そのときは `brain/` を `robot/` の隣に残す。スクリプトで置く場合は、隣ではなく `python/brain` に入る。カメラは fly-car と同じく Linux 側。マイコンのスケッチは STS3032（右 ID 1、左 ID 2、Serial1 の D0/D1）だけで、顔の LED はまだ無い。

ボードが無くても、車輪を送らずに画面だけ確認できる。

```bash
python3 robot/python/main.py --dry
```

標準の圧縮 5 での分散学習は、おおよそ次の通り。秒数はすべて生物分を `DEFAULT_COMPRESSION` で割ったもので、画面の表示が正である。生物の 24 時間はロボットの 4.8 分。バツは「周を始める」より前に押しても入る。画面が休息・待機でも、赤のバツは S と ARM を増やす。LTM が増えるのは、周を終えたあとの休息である。青のバツは S を増やさない。ボタンの順、自動の手順、記憶の保存は `robot/README.md`。

1. 赤のパネルを CS+、青を CS− として、スタートから 50 cm ほど前に置く。色の数え方と既定の門は fly-car がこのカメラで合わせたもの（`robot/python/color_thresholds.json`）。赤は色相 322° 以上、青は 180–220°。色相 0° や 240° のパネルが数えられないときは、そのファイルの `hue_low` か `hue_high` を広げる。
2. 画面で「分散」「5 周」を選び「自動で始める」。人がやるのは紙を出し入れすることだけである。表示は「赤を見せて」「青を見せて」「休憩中、何も見せないで」「終了」。
3. 赤は 4 秒。見えて 0.2 秒たつと、0.24 秒おきに罰が入る。バツは押さなくてよい。不応期は 0.2 秒。
4. 青は 4 秒、罰なし。
5. 休息は 3 秒。これが生物の 15 分で、長期記憶の間隔になる。門は 2 秒（10 生物分）。2 秒未満で次の周が終わると疲労になり、窓は開かない。
6. 5 周のあと、直後のテストが 9 秒、翌日まで 4.8 分、翌日のテストが 9 秒。終わると記憶が `~/fly-memento-data/memories/` に残る。分散 5 周の全体は 5 分 58 秒。
7. 手でやるときは「周を始める」とバツも使える。赤 4 秒、青 4 秒、休息 3 秒が、上と同じ生物時間である。

集中は休息が 3 秒ではなく 0.4 秒（2 生物分）である。ARM は乗るが LTM は乗らず、生物の 72 時間（14.4 分）には分散より薄い。

圧縮を 1 に戻すと、上の 4 秒は 20 秒、3 秒は 15 秒、4.8 分は 24 分になる。生物時間は変わらない。

車輪の m/s から steps/s への倍率は fly-car の STS3032 換算（車輪径 60 mm、4096 steps/rev、上限 7000）である。床で計り直していない。FM90 の死角（前進 13 未満、後退シフト 36）は切ってある。シミュレーションの暗いバイアス 0.35 は実機では切ってある（`EXPLORE_BIAS = 0`）。fly-car と同じく、色が無いときは止る。その前進が要るときだけ 0.35 に戻す。

バンパは付けていない。罰は画面の「罰」、報酬は画面の「報酬」、急に広がった色は迫りである。迫りは画面で切れる。D2 は空いている。

## 正直な注記

- **MP1–MV1 のギャップ結合 ε は作業仮説である。** 同時記録も、色素のカップリングも、イネキシンの操作も無い。共有入力だけではモデルが同期せず、同側の膜の近接は選択的で、ごく小さいコンダクタンスで足りる、というところまで。切ると同期が消え、一致検出（COI）では LTM が落ちる。平均（ADD）では落ちない。行動への効果は、下流が「同時」を読むか「平均」を読むかに掛かっている。
- **記憶の時定数はすべて仮定**である。定性的な向きは Plaçais 2012 と Berry 2012 に合わせた。`kL` は、圧縮した分散学習で LTM が見えるように、先行の行動モデルの 4 倍にしてある。集中の疲労（振動を −0.5 へ押す）は、データから導いたものではなく、外から置いている。
- 同梱した振動子の 4 セットは、周期・同期・ε=0 での一致の落ち方が設計メモのチェックに合うように選んだ代表である。研究ログの 111 セットからの抽選そのものではない。
- テストは脳のコピーで行い、試行の時間も消去も進まない。実機では 1 回の選択が数十秒かかり、そのあいだにも記憶は動く。
- センサは理想化している。カメラの赤と青は、アリーナのランプの代理であり、同じ強度にはなっていない。`COLOR_GAIN` は仮のつまみである。色の門は fly-car がこのカメラで合わせたもので、赤は色相 322° 以上（色相 0° は赤の紙ではない）。
- 数値はモデルの中の話で、ハエで測った記憶量ではない。

式をコードに合わせて書いたものは [docs/MODEL.md](docs/MODEL.md)。設計の対応表、計算量（1 ステップ約 9600 flop、状態約 4.5 kB、50 Hz で M33 の 1% 未満）、ハードウェアの割り当ては [docs/DESIGN.md](docs/DESIGN.md)。研究ログは [docs/SUMMARY.md](docs/SUMMARY.md)。ポスターは [docs/poster/poncho_e.html](docs/poster/poncho_e.html)。

## ライセンス

MIT。Copyright (c) 2026 Nobuhiro Kuroiwa。

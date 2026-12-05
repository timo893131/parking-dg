.PHONY: synth smoke sanity eval clean help test test-fast notebook

help:
	@echo "make synth   產生合成資料並轉成 YOLO 格式（本機離線）"
	@echo "make smoke   煙霧測試：2 epochs，必須 3 分鐘內綠燈"
	@echo "make sanity  資料集健檢"
	@echo "make eval    跨子集評估（需先有 runs/baseline/weights/best.pt）"
	@echo "make test    單元測試 + 實際執行 Colab notebook（合成資料、CPU，約 2 分鐘）"
	@echo "make test-fast  只跑不需推論的單元測試（數秒）"
	@echo "make notebook   由 tools/build_colab_notebook.py 重新產生 notebooks/colab_runner.ipynb"

synth:
	python -m src.data.make_synth --out data/synth
	python -m src.data.ccpd_to_yolo --data-root data/synth --out workspace/ds_synth \
		--n-train 160 --n-val 40 --n-test 40
	python -m src.data.sanity --ds workspace/ds_synth --out reports/data_sanity_synth.md

smoke:
	python -m src.train --config configs/exp_baseline.yaml --smoke
	python -m src.eval --weights runs/smoke/weights/best.pt --ds workspace/ds_synth \
		--exp smoke --out results/

sanity:
	python -m src.data.sanity --ds workspace/ds --out reports/data_sanity.md

eval:
	python -m src.eval --weights runs/baseline/weights/best.pt --ds workspace/ds \
		--exp baseline --out results/

clean:
	rm -rf runs/smoke workspace/ds_synth data/synth results/smoke_eval.*

test:
	python -m pytest -q

test-fast:
	python -m pytest -q -m "not slow"

notebook:
	python tools/build_colab_notebook.py

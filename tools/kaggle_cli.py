"""在 Claude Code 雲端環境呼叫 Kaggle CLI 的包裝（本機一般使用直接用 `kaggle` 即可）。

這個環境的 Kaggle token 由網路 proxy 注入在 Authorization header，行程裡沒有真的 token。
Kaggle CLI 啟動時會把 token 放進 request body 呼叫 IntrospectToken，proxy 無法替換 body，
所以這裡只略過那一次本地檢查；帳號身分以實際 API 回應（例如 `kernels list --mine` 的 author）確認。
不讀寫任何 token 檔。用法：KAGGLE_USER=<帳號> python tools/kaggle_cli.py <kaggle 子指令...>
"""
import os
import sys

os.environ.setdefault("KAGGLE_API_TOKEN", "proxy-injected")
from kagglesdk.security.services import oauth_service  # noqa: E402
from kagglesdk.security.types.oauth_service import IntrospectTokenResponse  # noqa: E402


def _introspect(self, request=None):
    r = IntrospectTokenResponse()
    r.active = True
    r.username = os.environ["KAGGLE_USER"]
    return r


oauth_service.OAuthClient.introspect_token = _introspect
from kaggle.cli import main  # noqa: E402

sys.argv = ["kaggle"] + sys.argv[1:]
main()

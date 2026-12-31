import unittest
from unittest import mock
from urllib.error import HTTPError

from pysus.online_data import IBGE
from pysus.preprocessing import sinan


class TestRequestsTimeout(unittest.TestCase):
    def test_get_geocodes_sets_timeout(self):
        sinan.get_geocodes.cache_clear()
        response = mock.Mock()
        response.json.return_value = {
            "municipios": [{"c": "3304557", "n": "Rio de Janeiro", "s": "RJ"}]
        }
        with mock.patch.object(
            sinan.requests, "get", return_value=response
        ) as get:
            result = sinan.get_geocodes(3304557)
        sinan.get_geocodes.cache_clear()

        self.assertEqual(result, ["Rio de Janeiro", "RJ"])
        self.assertEqual(get.call_args.kwargs["timeout"], 60)

    def test_get_sidra_table_fallback_sets_timeout(self):
        error = HTTPError("https://apisidra.ibge.gov.br", 500, "", None, None)
        with mock.patch.object(
            IBGE, "get_legacy_session", side_effect=error
        ), mock.patch.object(IBGE.requests, "get") as get:
            result = IBGE.get_sidra_table(200, territorial_level=6)

        self.assertIsNone(result)
        self.assertEqual(get.call_args.kwargs["timeout"], 60)

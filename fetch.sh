set -eu
mkdir -p data models results
get() {
 test -s "data/$1" || (curl -fsSL --retry 3 "$2" -o "data/$1.part" && mv "data/$1.part" "data/$1")
}
get wiki.parquet https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.tr/train-00001-of-00002.parquet
get tr.json https://huggingface.co/bonur/gpt2-turkish-tokenizer/resolve/1448d26b5a2ead52c13e61ec8eaeeba44df4a587/tokenizer.json
get trendyol.model https://huggingface.co/Trendyol/Trendyol-LLM-7b-chat-v1.0/resolve/3bf47571cef21bcaadbbcef8ca65307f3ad46614/tokenizer.model
for split in test train; do
 get "$split.conllu" "https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/r2.16/tr_boun-ud-$split.conllu"
done
wait
get news.csv https://huggingface.co/datasets/yankihue/turkish-news-categories/resolve/e6895ab28c0a0f928636efbc02d743f1b4e5eb7f/turkish_news.csv
get cnn.parquet https://huggingface.co/datasets/denizzhansahin/Turkish_News_CNN-News-2024/resolve/e5b060596a187e1d27231d5f83d9ad95f223e028/data/validation-00000-of-00001.parquet
get web.parquet https://huggingface.co/datasets/moganai/mogan-turkish-web/resolve/4f1337fed9cdc6d6c0cc7bcc59fb1bafd491c0d0/data/train-00000-of-00392.parquet
get articles.parquet https://huggingface.co/datasets/denizzhansahin/Turkish_News-2024/resolve/bb412e04ac607fc2e8879e0f44f92de636f40d22/data/train-00000-of-00001.parquet
get opus.parquet https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/805090dc28bf78897da9641cdf08b61287580df9/en-tr/test-00000-of-00001.parquet
wait
get imst.conllu https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-IMST/r2.16/tr_imst-ud-test.conllu

"""
This file is used to sample the first 12 sentences from the news article instances, which are downloaded from
https://huggingface.co/datasets/RealTimeData/bbc_news_alltime
We employ the articles from 2017-01 to 2024-12, with a total of 96 months
"""

import json
import pandas
from tqdm import tqdm
from nltk import sent_tokenize


def clean(text):
    text = text.split()
    text = ' '.join(text)
    text = sent_tokenize(text)
    text = text[:12]
    text = ' '.join(text)
    return text


def load_corpus():
    articles = []
    pbar = tqdm(total=8 * 12)
    for year in [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        for month in range(1, 13):
            name = '{}-{:02}'.format(year, month)
            data = pandas.read_csv(f'NewsBase/{name}.csv', encoding='utf-8')
            for index, item in data.iterrows():
                content = item['content']
                if not isinstance(content, str):
                    continue
                content = clean(content)
                articles.append(content)
            pbar.update()
    return articles


def main():
    articles = load_corpus()
    print(len(articles))
    json.dump(articles, open('articles.json', 'w'))


if __name__ == '__main__':
    main()

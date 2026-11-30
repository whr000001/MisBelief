"""
This file is used to classify each news article into 8 categories, including
Arts, Culture, and Entertainment
Business and Finance
Crime
Health and Wellness
Lifestyle and Fashion
Politics
Science and Technology
Sports
We employ a fine-turning roberta-based classifier downloaded from:
https://huggingface.co/dstefa/roberta-base_topic_classification_nyt_news
"""
import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import pipeline


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_path = 'dstefa/roberta-base_topic_classification_nyt_news'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
pipe = pipeline('text-classification', model=model, tokenizer=tokenizer, device=device,
                truncation=True, padding=True, max_length=512)


@torch.no_grad()
def predict_topic(text):
    res = pipe(text)
    return res[0]['label']


def main():
    data = json.load(open('articles.json'))
    print(len(data))
    categorical = []
    for item in tqdm(data):
        # print(item)
        categorical.append(predict_topic(item))
        # input()
    json.dump(categorical, open('categorical.json', 'w'))


if __name__ == '__main__':
    main()

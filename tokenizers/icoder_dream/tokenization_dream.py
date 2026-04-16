# Copyright 2018 The Open AI Team Authors and The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Ke Lin.
"""Tokenization classes for Dream."""

from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers.tokenization_utils_fast import AddedToken, PreTrainedTokenizerFast
from transformers.utils import logging

__all__ = ["DreamTokenizer"]

logger = logging.get_logger(__name__)

VOCAB_FILES_NAMES = {
    "vocab_file": "vocab.json",
    "merges_file": "merges.txt",
}

# Special regex to pre-tokenize on whitespace and punctuation
PRETOKENIZE_REGEX = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|beginoftext|>",
    "<|mask|>",
    # above are fixed by DreamTokenizer, the following are added for ICoder
    "<|unk|>",
    "<tool_response>",
    "</tool_response>",
    "<iconv>",
    "</iconv>",
    "<ithink>",
    "</ithink>",
    "<ioutput>",
    "</ioutput>",
]


def parse_assistant_raw_iresponse(
    assistant_response_text: str, strict: bool = False
) -> list[dict[str, str]]:
    """
    Parse the raw text interleaved response from the assistant into a list of dicts with "think" and "output" keys (interleaved format).

    Args:
        tokenizer (DreamTokenizer): The DreamTokenizer instance.
        assistant_response_text (str): The raw text response from the assistant. It should begin with `<|im_start|>assistant`
            and end with `<|im_end|>`.
        strict (bool): Whether to raise an error on parsing failure. If False, will try to return a best-effort parse.

    Returns:
        A list of dicts representing the parsed response. Each dict has "think" (str) and "output" (str) keys.

    Example:
        >>> text = '''<|im_start|>assistant
        ... <iconv>
        ... <ithink>Let me think about this</ithink>
        ... <ioutput>def hello(): pass</ioutput>
        ... </iconv>
        ... <iconv>
        ... <ithink>Now add print</ithink>
        ... <ioutput></ioutput>
        ... </iconv><|im_end|>'''
        >>> result = parse_assistant_raw_iresponse(tokenizer, text)
        >>> # result = [{"think": "Let me think about this", "output": "def hello(): pass"},
        >>> #           {"think": "Now add print", "output": ""}]
    """
    import re

    result: list[dict[str, str]] = []

    # Strip the assistant header and footer if present
    text = assistant_response_text.strip()
    if text.startswith("<|im_start|>assistant"):
        text = text[len("<|im_start|>assistant") :]
    if text.endswith("<|im_end|>"):
        text = text[: -len("<|im_end|>")]
    text = text.strip()

    # Pattern to match each <iconv>...</iconv> block
    iconv_pattern = re.compile(r"<iconv>\s*(.*?)\s*</iconv>", re.DOTALL)
    # Pattern to extract <ithink>...</ithink> and <ioutput>...</ioutput> within a block
    ithink_pattern = re.compile(r"<ithink>(.*?)</ithink>", re.DOTALL)
    ioutput_pattern = re.compile(r"<ioutput>(.*?)</ioutput>", re.DOTALL)

    iconv_matches = iconv_pattern.findall(text)

    if not iconv_matches and strict:
        raise ValueError("No <iconv> blocks found in the assistant response text.")

    for iconv_content in iconv_matches:
        think_match = ithink_pattern.search(iconv_content)
        output_match = ioutput_pattern.search(iconv_content)

        if strict:
            if not think_match:
                raise ValueError(f"Missing <ithink> in iconv block: {iconv_content[:100]}...")
            if not output_match:
                raise ValueError(f"Missing <ioutput> in iconv block: {iconv_content[:100]}...")

        think_content = think_match.group(1) if think_match else ""
        output_content = output_match.group(1) if output_match else ""

        result.append({"think": think_content, "output": output_content})

    return result


class DreamTokenizer(PreTrainedTokenizerFast):
    """
    Construct a Dream tokenizer. Based on byte-level Byte-Pair-Encoding, from GPT-2.

    This tokenizer has been trained to treat spaces like parts of the tokens (a bit like sentencepiece) so a word will
    be encoded differently whether it is at the beginning of the sentence (without space) or not:

    ```python
    >>> from dream import DreamTokenizer

    >>> tokenizer = DreamTokenizer.from_pretrained("...")
    >>> tokenizer("Hello world")["input_ids"]
    [9707, 1879]

    >>> tokenizer(" Hello world")["input_ids"]
    [21927, 1879]
    ```

    You can get around that behavior by passing `add_prefix_space=True` when instantiating this tokenizer or when you
    call it on some text, but since the model was not pretrained this way, it might yield a decrease in performance.

    <Tip>

    When used with `is_split_into_words=True`, this tokenizer will add a space before each word (even the first one).

    </Tip>

    This tokenizer inherits from [`TokenizersBackend`] which contains most of the main methods. Users should refer to
    this superclass for more information regarding those methods.

    Args:
        vocab_file (`str`):
            Path to the vocabulary file.
        merges_file (`str`):
            Path to the merges file.
        errors (`str`, *optional*, defaults to `"replace"`):
            Paradigm to follow when decoding bytes to UTF-8. See
            [bytes.decode](https://docs.python.org/3/library/stdtypes.html#bytes.decode) for more information.
        unk_token (`str`, *optional*, defaults to `"<|unk|>"`):
            The unknown token. A token that is not in the vocabulary cannot be converted to an ID and is set to be this
            token instead.
        bos_token (`str`, *optional*, defaults to `"<|beginoftext|>"`):
            The beginning of sequence token.
        eos_token (`str`, *optional*, defaults to `"<|endoftext|>"`):
            The end of sequence token.
        pad_token (`str`, *optional*, defaults to `"<|endoftext|>"`):
            The token used for padding, for example when batching sequences of different lengths.
        add_prefix_space (`bool`, *optional*, defaults to `False`):
            Whether or not to add an initial space to the input. This allows to treat the leading word just as any
            other word. (GPT2 tokenizer detect beginning of words by the preceding space).
        add_bos_token (`bool`, *optional*, defaults to `False`):
            Whether or not to add an initial beginning of sentence token to the input. This allows to treat the leading
            word just as any other word.
        vocab (`str` or `dict[str, int]`, *optional*):
            Custom vocabulary dictionary. If not provided, vocabulary is loaded from `vocab_file`.
        merges (`str` or `list[str]`, *optional*):
            Custom merges list. If not provided, merges are loaded from `merges_file`.
    """

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]
    # model = BPE

    def __init__(
        self,
        vocab_file: str | None = None,
        merges_file: str | None = None,
        vocab: str | dict[str, int] | None = None,
        merges: str | list[str] | None = None,
        errors: str = "replace",
        unk_token: AddedToken | str = "<|unk|>",
        bos_token: AddedToken | str = "<|beginoftext|>",
        eos_token: AddedToken | str = "<|endoftext|>",
        pad_token: AddedToken | str | None = "<|endoftext|>",
        mask_token: AddedToken | str = "<|mask|>",
        add_prefix_space=False,
        **kwargs,
    ):
        import json

        if add_prefix_space:
            logger.warning(
                "`add_prefix_space=True` is not recommended for DreamTokenizer since the model was not pretrained this way. "
                "Using it might yield a decrease in performance."
            )
        self.add_prefix_space = add_prefix_space

        # If file paths are provided, load from files
        # NOTE: This is used in `from_pretrained` method
        if vocab_file is not None and vocab is None:
            with open(vocab_file, "r", encoding="utf-8") as f:
                vocab = json.load(f)

        if merges_file is not None and merges is None:
            merges = []
            with open(merges_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.split()
                        if len(parts) == 2:
                            merges.append((parts[0], parts[1]))

        self._vocab = vocab if vocab is not None else {}
        self._merges = merges or []
        self._tokenizer = Tokenizer(
            BPE(
                vocab=self._vocab,
                merges=self._merges,
                dropout=None,
                continuing_subword_prefix="",
                end_of_word_suffix="",
                fuse_unk=False,
            )
        )
        self._tokenizer.normalizer = normalizers.NFC()
        self._tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(
                    pattern=Regex(PRETOKENIZE_REGEX),
                    behavior="isolated",
                ),
                pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space, use_regex=False),
            ]
        )
        self._tokenizer.decoder = decoders.ByteLevel()
        self.add_tokens(
            [
                AddedToken(t, lstrip=False, rstrip=False, special=True, normalized=False)
                for t in SPECIAL_TOKENS
                if t not in self._vocab
            ]
        )
        super().__init__(
            vocab_file=vocab_file,
            merges_file=merges_file,
            errors=errors,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            mask_token=mask_token,
            add_prefix_space=add_prefix_space,
            tokenizer_object=self._tokenizer,
            **kwargs,
        )


if __name__ == "__main__":
    import json
    import os
    import sys

    cur_dir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(cur_dir, "tokenizer_data", "vocab.json"), "r", encoding="utf-8") as vf:
        vocab = json.load(vf)

    merges = []
    with open(os.path.join(cur_dir, "tokenizer_data", "merges.txt"), "r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))

    with open(
        os.path.join(cur_dir, "tokenizer_data", "chat_template.jinja"), "r", encoding="utf-8"
    ) as cf:
        chat_template = cf.read()

    from transformers import PreTrainedTokenizerBase

    tokenizer: PreTrainedTokenizerBase
    tokenizer = DreamTokenizer(
        vocab=vocab,
        merges=merges,
        chat_template=chat_template,
    )
    tokenizer.save_pretrained(os.path.join(cur_dir, "tokenizer_data"))

    # Now from_pretrained will correctly load vocab and merges
    tokenizer = DreamTokenizer.from_pretrained(os.path.join(cur_dir, "tokenizer_data"))

    iconv1 = [
        {"role": "user", "content": "Hello!"},
        {
            "role": "assistant",
            "icontent": [
                {"think": "Some reasoning here.", "output": "def add(a, b):\n    return a + b"},
                {"think": "Other reasoning here.", "output": "\nprint(add(2, 3))"},
            ],
        },
        {"role": "user", "content": "Great! Now explain how it works."},
        {
            "role": "assistant",
            "content": "Sure! The function `add` takes two arguments and returns their sum.",
        },
    ]

    print(tokenizer.apply_chat_template(iconv1, tokenize=False))
    print(
        tokenizer.apply_chat_template(
            [iconv1],
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
            max_length=256,
            padding="max_length",
            truncation=True,
            tokenizer_kwargs={
                "padding_side": "left",
            },
        )
    )

    # with open(os.path.join(cur_dir, "tmp_example.json"), "r") as f:
    #     iconv2 = json.load(f)["messages"]

    # print(tokenizer.apply_chat_template(iconv2, tokenize=False))
    # print(tokenizer.apply_chat_template(iconv2, tokenize=True))

    # Test parse_assistant_raw_iresponse
    print("\n" + "=" * 50)
    print("Testing parse_assistant_raw_iresponse:")
    print("=" * 50)

    # Parsing test on `iconv1`
    # Generate raw text from iconv1 using chat template
    raw_text = tokenizer.apply_chat_template(iconv1, tokenize=False)
    # Extract the first assistant response (the one with icontent)
    # Find the assistant block
    import re

    assistant_pattern = re.compile(r"(<\|im_start\|>assistant.*?<\|im_end\|>)", re.DOTALL)
    assistant_matches = assistant_pattern.findall(raw_text)
    if assistant_matches:
        first_assistant_raw = assistant_matches[
            0
        ]  # Get the first assistant response (with icontent)
        print(f"\nRaw assistant text:\n{first_assistant_raw}")
        print("\nParsed result:")
        parsed = parse_assistant_raw_iresponse(tokenizer, first_assistant_raw)
        for i, item in enumerate(parsed):
            print(f"  [{i}] think: {item['think']!r}")
            print(f"      output: {item['output']!r}")

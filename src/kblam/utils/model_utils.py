from transformers import AutoModelForCausalLM, AutoTokenizer

from kblam.models.kblam_processor import EncoderArgs, KBLaMProcessor
from kblam.models.llama3_model import KblamLlamaForCausalLM
from kblam.models.phi3_model import KBLaMPhi3ForCausalLM
from kblam.utils.device_utils import get_device


def load_model_and_processor(
    model_path: str,
    tokenizer_path: str,
    encoder_name: str,
    kb_layer_frequency: int,
    encoder_dir: str,
    endpoint_url: str,
    token: str | None = None,
    get_oai_embd_online: bool = False,
) -> tuple[AutoModelForCausalLM, KBLaMProcessor]:
    device = get_device()
    if "llama" in model_path:
        model = KblamLlamaForCausalLM.from_pretrained(
            model_path,
            device_map=None,
            torch_dtype="auto",
            trust_remote_code=True,
        ).bfloat16()
        model.to(device)
    else:
        model = KBLaMPhi3ForCausalLM.from_pretrained(
            model_path,
            device_map=None,
            torch_dtype="auto",
            trust_remote_code=True,
        ).bfloat16()
        model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    args = EncoderArgs(
        encoder_name=encoder_name,
        hidden_size=model.config.hidden_size,
        num_hidden_layers=model.config.num_hidden_layers,
        kb_layer_frequency=kb_layer_frequency,
        encoder_dir=encoder_dir,
        projector_type="linear",
        endpoint_url=endpoint_url,
    )

    processor = KBLaMProcessor(tokenizer, args, get_oai_embd_online, token)
    return model, processor

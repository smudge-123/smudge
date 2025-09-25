from smudge.attack.logits_measurement import logits_measurement, LogitsAttackedModel
from smudge.attack.rephrasing import rephrasing, RephraseAttackedModel
from smudge.attack.logit_sampling_attacks import logit_sampling, LogitSamplinAttackModel
from smudge.attack.perplexity_filtering import perplexity_filtering, PerplexityFilteringAttackModel

ATTACK_ALGOS = {
    "logits_measurement": {"prepare": logits_measurement, "class": LogitsAttackedModel},
    "rephrasing": {"prepare": rephrasing, "class": RephraseAttackedModel},
    "logit_sampling": {"prepare": logit_sampling, "class": LogitSamplinAttackModel},
    "perplexity_filtering": {"prepare": perplexity_filtering, "class": PerplexityFilteringAttackModel},
    # add more attack algos HERE
    # add with the following format:
    # "attack_algo": {"prepare": prepare_function, "class": AttackClass}
    
    # FYI they should obey the following signatures:
    # prepare: (model_checkpoint, **config_params) -> (attack_config, metadata)
    #   - attack_config: dict that can be fed to AttackClass.from_config()
    #   - metadata: dict with attack metadata
    # class: Attack model class with from_config() classmethod
}

def check_attack_algo(algo_name: str) -> bool:
    """
    Check if the attack algo is supported.
    """
    if algo_name not in ATTACK_ALGOS:
        raise ValueError(
            f"Attack type {algo_name} not implemented! "
            f"Only {', '.join(ATTACK_ALGOS.keys())} are supported."
        )
    
    return True

V3_CODE_HASH = '3c502533295d01d9e1880a02a2f9bd94cf51b78fe190e77ebd66012ef064d040'
# Shared engine configuration (identifiers kept as trained: they are part of the saved checkpoints and fingerprints).
import copy, hashlib, contextlib

V3 = dict(version='hu_refine_v3_20261027', seed=C.seed,
          patch=(64, 128, 128), batch_size=1, accumulation=2,
          epochs=100, updates_per_epoch=200, warmup=5,
          lr_backbone=3e-5, lr_new=2e-4, weight_decay=1e-4,
          ema_decay=0.99, val_every=5, positive_probability=0.70,
          workers=C.workers, overlap=0.5, inference_batch=1,
          tta=False, dice_target=0.60, init_run='baseline',
          train_matched_control=True, run_heldout=False)
V3_CK = RUN_CK / V3['version']
V3_RES = RUN_RES / V3['version']
for p in (V3_CK, V3_RES): p.mkdir(parents=True, exist_ok=True)

def v3_json(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    os.replace(tmp, path)

def v3_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()

def v3_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def v3_amp():
    return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == 'cuda')

def v3_runtime_code_hash():
    # Hash actual executed implementation, excluding notebook execution filenames
    # and line numbers so a harmless rerun does not invalidate a checkpoint.
    import types
    def encode(value):
        if isinstance(value, types.CodeType):
            return dict(bytecode=value.co_code.hex(), constants=[encode(v) for v in value.co_consts],
                names=value.co_names, variables=value.co_varnames, free=value.co_freevars,
                cells=value.co_cellvars, arguments=(value.co_argcount,value.co_kwonlyargcount,value.co_posonlyargcount))
        if isinstance(value, (tuple,list)): return [encode(v) for v in value]
        if isinstance(value, frozenset): return sorted([encode(v) for v in value], key=repr)
        if isinstance(value, bytes): return dict(bytes=value.hex())
        if isinstance(value,(str,int,float,bool)) or value is None: return value
        return repr(value)
    names = ('_gk','blur3d','crop3','HUDecouple','ResBlock','Encoder','HUDNet','HURefineV3','V3Dataset',
             'v3_loader','v3_seg_loss','v3_loss','v3_ema_update','v3_predict','v3_metrics','v3_validation','v3_train',
             'v3_evaluate','v3_pair','v3_paired_dice','v3_bins','v3_report')
    implementations = {}
    for name in names:
        obj = globals()[name]
        if isinstance(obj,type):
            implementations[name] = {key:encode(fn.__code__) for key,fn in obj.__dict__.items() if isinstance(fn,types.FunctionType)}
        else:
            while hasattr(obj, '__wrapped__'): obj = obj.__wrapped__
            implementations[name] = dict(code=encode(obj.__code__), defaults=encode(obj.__defaults__))
    return v3_digest(dict(release=V3_CODE_HASH, implementations=implementations))

def v3_split_check():
    for name, frame in [('train', train_df), ('validation', val_df), ('test', test_df), ('external', ext_df)]:
        if frame[['dataset', 'case_id']].duplicated().any(): raise ValueError(f'Duplicate cases: {name}')
    groups = [set(f.patient_id.astype(str)) for f in (train_df, val_df, test_df)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError('PANORAMA patient overlap between partitions')
    if not train_df.positive.any() or not val_df.positive.any(): raise ValueError('Positive cases required')
    return v3_digest(meta[['dataset', 'case_id', 'patient_id', 'split']].astype(str).sort_values(['dataset', 'case_id']).to_dict('records'))

V3_SPLIT_HASH = v3_split_check()
v3_json(V3_RES / 'config.json', dict(config=V3, split_hash=V3_SPLIT_HASH,
    selection='mean positive-case tumor Dice on complete development validation set; EMA weights',
    status='exploratory after earlier validation inspection; target is not a measured result',
    scope='segmentation inside label-derived pancreas ROI inherited from original preprocessing',
    baseline_policy='original runs unchanged; matched continued-training control uses same loss, sampling and budget'))
print("Engine · Dice target:", V3["dice_target"], "| full development validation:", len(val_df),
      '| warm start:', V3['init_run'], '| matched control:', V3['train_matched_control'])
print('Existing ROI preprocessing uses ground-truth anatomy. Results describe ROI-conditioned segmentation.')
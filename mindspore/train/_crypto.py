"""Crypto method for mindspore."""
import struct
from Crypto import Random
from Crypto.Cipher import AES

from mindspore import log as logger


WORK_MODE = {
    'CFB': AES.MODE_CFB,
    'GCM': AES.MODE_GCM,
    'CBC': AES.MODE_CBC,
    'CTR': AES.MODE_CTR,
}

ENCRYPT_MAGIC = b'\x6C\x7B\x8C\x9D' # The file header of the encrypted file contains this magic number.


def _pad(data):
    """Pad data by PKCS#7."""
    pad_length = 16 - len(data) % 16
    data += bytes([pad_length]*pad_length)
    return data


def _unpad(pad_data):
    """Unpad data by PKCS#7."""
    pad_length = int(pad_data[-1])
    data = pad_data[0: -pad_length]
    return data


def _encrypt(plain_data, enc_key, enc_mode):
    """Encrypt plain_data by enc_key according to enc_mode."""
    parse_mode = enc_mode.upper().split('-')
    if not isinstance(enc_key, bytes):
        msg = 'Type of enc_key must be bytes, but got {}'.format(type(enc_key))
        logger.error(msg)
        raise TypeError(msg)
    if len(parse_mode) != 2:
        msg = 'Encrypt mode \'{}\' is invalid.'.format(enc_mode)
        raise ValueError(msg)
    sy_mode, work_mode = parse_mode[0], parse_mode[1]
    if sy_mode not in ['AES']:
        msg = 'Symmetric encryption method \'{}\' is not supported.'.format(sy_mode)
        logger.error(msg)
        raise ValueError(msg)
    if work_mode not in WORK_MODE.keys():
        msg = 'Working mode \'{}\' is not supported.'.format(work_mode)
        logger.error(msg)
        raise ValueError(msg)

    iv = Random.new().read(AES.block_size)
    if sy_mode == 'AES':
        mode = WORK_MODE[work_mode]
        if mode == AES.MODE_CTR:
            sy_cipher = AES.new(enc_key, mode)
            iv = sy_cipher.nonce
        else:
            sy_cipher = AES.new(enc_key, mode, iv)
        cipher_data = sy_cipher.encrypt(_pad(plain_data))

    cipherModelData = ENCRYPT_MAGIC
    cipherModelData += struct.pack('>I', len(iv))
    cipherModelData += iv
    cipherModelData += cipher_data
    return cipherModelData


def _decrypt(ckpt_path, dec_key, dec_mode):
    """Decrypt cipher_data by dec_key according to dec_mode."""
    # Parse dec_mode
    parse_mode = dec_mode.upper().split('-')
    if not isinstance(dec_key, bytes):
        msg = 'Type of dec_key must be bytes, but got {}'.format(type(dec_key))
        logger.error(msg)
        raise TypeError(msg)
    if len(parse_mode) != 2:
        msg = 'Encrypt mode \'{}\' is invalid.'.format(dec_mode)
        logger.error(msg)
        raise ValueError(msg)
    sy_mode, work_mode = parse_mode[0], parse_mode[1]
    if sy_mode not in ['AES']:
        msg = 'Symmetric encryption method \'{}\' is not supported.'.format(sy_mode)
        logger.error(msg)
        raise ValueError(msg)
    if work_mode not in WORK_MODE.keys():
        msg = 'Working method \'{}\' is not supported.'.format(work_mode)
        logger.error(msg)
        raise ValueError(msg)

    with open(ckpt_path, 'rb') as f:
        magic_sign = f.read(4)
        iv_size = struct.unpack('>I', f.read(4))[0]
        iv = f.read(iv_size)
        enc_data = f.read()
    if magic_sign != ENCRYPT_MAGIC:
        msg = 'Decryption failed, file \'{}\' is not an encrypted file.'.format(ckpt_path)
        logger.error(msg)
        raise ValueError(msg)

    if sy_mode == 'AES':
        mode = WORK_MODE[work_mode]
        if mode == AES.MODE_CTR:
            sy_cipher = AES.new(dec_key, mode, nonce=iv)
        else:
            sy_cipher = AES.new(dec_key, mode, iv)
        plain_data = _unpad(sy_cipher.decrypt(enc_data))
    return plain_data
